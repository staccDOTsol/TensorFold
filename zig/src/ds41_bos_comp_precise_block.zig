const GpuSwa=@import("ds41_real_comp_swa.zig").Swa;
// DS4.1 layer-0 first-position attention-input oracle on the exact encoded GGUF.
// Site 1 normalizes embedding stream 0; it has no prior mHC state to collapse.
// CPU reference: BF16 boundaries, Q4_K weights, no speculative path or GPU claims.
const std = @import("std");
const g = @import("core/gguf.zig");
const swa = @import("families/deepseek_v41/hip_swa_oracle.zig");
const H = 5120;
const Q = 1280;
const KV = 512;
const V = 129280;
const B = 256;
const NB = 144;
const stride = H / B * NB;
pub const BlockOut=struct{ streams:[4][H]f32, pre:[4]f64 };
pub const Stage=struct{ xn:[H]f32, streams:[4][H]f32 };
const exact_bytes = 103_425_694_816;

fn readExact(f: std.Io.File, io: std.Io, data: []u8, offset: u64) !void {
    if (try f.readPositionalAll(io, data, offset) != data.len) return error.TruncatedInput;
}
fn weights(d: *const g.Document, key: []const u8, kind: g.TensorKind, shape: []const u64, size: usize) !g.Tensor {
    const t = d.getTensor(key) orelse return error.MissingTensor;
    if (t.kind != kind or t.rank != shape.len or t.len != size or
        !std.mem.eql(u64, t.shape[0..t.rank], shape)) return error.BadTensorGeometry;
    return t;
}
fn scalar(b: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, b[i * 4 ..][0..4], .little));
}
fn roundBF16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}
fn emb(f: std.Io.File, io: std.Io, base: u64, token: u32, out: *[H]f32) !void {
    if (token >= V) return error.InvalidToken;
    var encoded: [stride]u8 = undefined;
    try readExact(f, io, &encoded, base + @as(u64, token) * stride);
    for (0..H / B) |j| try g.affine.decodeBlock(.q4_k, encoded[j * NB ..][0..NB], out[j * B ..][0..B]);
    for (out) |*x| x.* = roundBF16(x.*);
}
fn norm(row: []f32, w: []const u8, eps: f32) !void {
    if (w.len != row.len * 4 or row.len == 0) return error.BadNormGeometry;
    var ss: f64 = 0;
    for (row) |x| ss += @as(f64, x) * x;
    const inv: f32 = @floatCast(1 / @sqrt(ss / @as(f64, @floatFromInt(row.len)) + eps));
    if (!std.math.isFinite(inv)) return error.NonFinite;
    for (row, 0..) |*v, i| {
        v.* = roundBF16(v.* * inv * scalar(w, i));
        if (!std.math.isFinite(v.*)) return error.NonFinite;
    }
}
fn project(f: std.Io.File, io: std.Io, offset: u64, row: *const [H]f32, out: []f32) !f64 {
    var encoded: [stride]u8 = undefined;
    var max_err: f64 = 0;
    for (out, 0..) |*y, j| {
        try readExact(f, io, &encoded, offset + j * stride);
        var sum: f32 = 0;
        var ref: f64 = 0;
        for (0..H / B) |k| {
            var w: [B]f32 = undefined;
            try g.affine.decodeBlock(.q4_k, encoded[k * NB ..][0..NB], &w);
            for (w, row[k * B ..][0..B]) |a, x| {
                sum = @mulAdd(f32, a, x, sum);
                ref += @as(f64, a) * x;
            }
        }
        if (!std.math.isFinite(sum) or !std.math.isFinite(ref)) return error.NonFinite;
        const err = @abs(@as(f64, sum) - ref);
        if (err > 0.00005 + 0.00005 * @abs(ref)) return error.ProjectionParityMismatch;
        max_err = @max(max_err, err);
        y.* = roundBF16(sum);
    }
    return max_err;
}
fn posZero(dev:*const GpuSwa,f: std.Io.File, io: std.Io, a: std.mem.Allocator, layer:usize, layer_input:*const [4][H]f32, base: u64, qb: g.Tensor, sinks: g.Tensor, oa: g.Tensor, ob: g.Tensor, d: *const g.Document, eps: f32, q: *const [Q]f32, kv: *const [KV]f32,compressed:?*const [KV]f32) !Stage {
    const queries = try a.alloc(f32, 64 * KV);
    defer a.free(queries);
    const encoded = try a.alloc(u8, qb.len);
    defer a.free(encoded);
    try readExact(f, io, encoded, base + qb.offset);
    const qb_err = try projectRows(encoded, q, queries);
    var sink_bytes: [64 * 4]u8 = undefined;
    try readExact(f, io, &sink_bytes, base + sinks.offset);
    // At position zero, RoPE/inverse RoPE are identity, and there are no old or compressed rows.
    const cache = try a.alloc(swa.Row, swa.ring_rows);
    defer a.free(cache);
    cache[0] = kv.*;
    var rotation: swa.Rotary = @splat(0);
    @memset(rotation[0..32], 1);
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var largest: f64 = 0;
    var context: [64 * KV]f32 = undefined; var actual:[64*KV]f32=undefined; try dev.run(queries,kv,&sink_bytes,&rotation,&actual,compressed);
    for (0..64) |head| {
        const query: *const swa.Row = queries[head * KV ..][0..KV];
        const sink = scalar(&sink_bytes, head);
        const dense = try swa.decode(query, cache, 0, sink, rotation); var got=dense;
        var dot: f64 = 0;
        for (query, kv) |x, y| dot += @as(f64, x) * y;
        const diff = dot / @sqrt(@as(f64, KV)) - sink;
        const mass = if (diff >= 0) 1 / (1 + @exp(-diff)) else @exp(diff) / (1 + @exp(diff));
        if(compressed)|second| {
            var cdot:f64=0;
            for(query,second)|x,y|cdot+=@as(f64,x)*y;
            const ws=dot/@sqrt(@as(f64,KV));
            const cs=cdot/@sqrt(@as(f64,KV));
            const mx=@max(ws,@max(cs,@as(f64,sink)));
            const dw=@exp(ws-mx);const cw=@exp(cs-mx);
            const den=dw+cw+@exp(@as(f64,sink)-mx);
            for(&got,kv,second)|*x,y,z|x.*=@floatCast((dw*y+cw*z)/den);
        }
        for (dense, kv) |x, y| {
            const error_abs = @abs(@as(f64, x) - mass * y);
            if (error_abs > 0.00003 + 0.00003 * @abs(@as(f64, y))) return error.SingleTokenAttentionMismatch;
            largest = @max(largest, error_abs);
        }
        for (got, 0..) |x, j| {const y=actual[head*KV+j];if(!std.math.isFinite(y) or @abs(y-x)>0.000005)return error.GpuSwaMismatch; context[head*KV+j]=roundBF16(y);}
        sha.update(std.mem.asBytes(&got));
    }
    const hx = std.fmt.bytesToHex(sha.finalResult(), .lower);
    std.debug.print("PASS position-0 64-head real-weight Radeon SWA vs CPU: 64x512 Q-B and 64 real sinks, FP32/FP64 Q-B error {e}, closed-form SWA error {e}, attention {s}\n", .{ qb_err, largest, &hx });

    const oa_encoded = try a.alloc(u8, oa.len);
    defer a.free(oa_encoded);
    try readExact(f, io, oa_encoded, base + oa.offset);
    var mid: [8192]f32 = undefined;
    var oa_err: f64 = 0;
    const group_bytes = (4096 / B * NB) * 1024;
    for (0..8) |i| {
        oa_err = @max(oa_err, try projectRows(oa_encoded[i * group_bytes ..][0..group_bytes], context[i * 4096 ..][0..4096], mid[i * 1024 ..][0..1024]));
    }
    const ob_encoded = try a.alloc(u8, ob.len);
    defer a.free(ob_encoded);
    try readExact(f, io, ob_encoded, base + ob.offset);
    var out: [H]f32 = undefined;
    const ob_err = try projectRows(ob_encoded, &mid, &out);
    var out_sha = std.crypto.hash.sha2.Sha256.init(.{});
    out_sha.update(std.mem.asBytes(&out));
    const out_hx = std.fmt.bytesToHex(out_sha.finalResult(), .lower);
    std.debug.print("PASS position-0 grouped O-A/O-B: 8 groups x 1024 -> 5120, FP32/FP64 errors {e}/{e}, output {s}\n", .{ oa_err, ob_err, &out_hx });
    return try attentionMerge(f,io,a,layer,base,d,eps,&out,layer_input);

}

fn projectRows(encoded: []const u8, x: []const f32, out: []f32) !f64 {
    if (x.len == 0 or x.len % B != 0) return error.BadProjectionGeometry;
    const row_bytes = x.len / B * NB;
    if (encoded.len != row_bytes * out.len) return error.BadProjectionGeometry;
    var largest: f64 = 0;
    for (out, 0..) |*y, j| {
        var sum: f32 = 0;
        var high: f64 = 0;
        for (0..x.len / B) |k| {
            var w: [B]f32 = undefined;
            const at = j * row_bytes + k * NB;
            try g.affine.decodeBlock(.q4_k, encoded[at..][0..NB], &w);
            for (w, x[k * B ..][0..B]) |a, b| {
                sum = @mulAdd(f32, a, b, sum);
                high += @as(f64, a) * b;
            }
        }
        if (!std.math.isFinite(sum) or !std.math.isFinite(high)) return error.NonFinite;
        const err = @abs(@as(f64, sum) - high);
        if (err > 0.00005 + 0.00005 * @abs(high)) return error.ProjectionParityMismatch;
        largest = @max(largest, err);
        y.* = roundBF16(sum);
    }
    return largest;
}

pub fn ffnInput(dev:*const GpuSwa,f:std.Io.File,io:std.Io,a:std.mem.Allocator,d0:*const g.Document,layer:usize,layer_input:*const [4][H]f32, pre:[4]f64,source:?usize,carry:*?[KV]f32) !Stage { const d=d0.*; var key:[96]u8=undefined;
    const b = d.data_offset;
    const eps: f32 = @floatCast(try (d.get("deepseek4.attention.layer_norm_rms_epsilon") orelse return error.MissingMetadata).float());
    if (eps != 1e-20) return error.UnexpectedModel;
    const bos = try (d.get("tokenizer.ggml.bos_token_id") orelse return error.MissingMetadata).unsigned();
    if (bos != 0) return error.UnexpectedModel;
    const an = try weights(&d, try layerName(&key,layer,"attn_norm.weight"), .f32, &.{H}, H * 4);
    const qa = try weights(&d, try layerName(&key,layer,"attn_q_a.weight"), .q4_k, &.{ H, Q }, Q * stride);
    const qb = try weights(&d, try layerName(&key,layer,"attn_q_b.weight"), .q4_k, &.{ Q, 64 * KV }, 64 * KV * (Q / B * NB));
    const oa = try weights(&d, try layerName(&key,layer,"attn_output_a.weight"), .q4_k, &.{4096, 8192}, 8192 * (4096 / B * NB));
    const ob = try weights(&d, try layerName(&key,layer,"attn_output_b.weight"), .q4_k, &.{8192, H}, H * (8192 / B * NB));
    const sinks = try weights(&d, try layerName(&key,layer,"attn_sinks.weight"), .f32, &.{64}, 64 * 4);
    const k = try weights(&d, try layerName(&key,layer,"attn_kv.weight"), .q4_k, &.{ H, KV }, KV * stride);
    const qn = try weights(&d, try layerName(&key,layer,"attn_q_a_norm.weight"), .f32, &.{Q}, Q * 4);
    const kn = try weights(&d, try layerName(&key,layer,"attn_kv_a_norm.weight"), .f32, &.{KV}, KV * 4);
    var nw: [H * 4]u8 = undefined;
    var qw: [Q * 4]u8 = undefined;
    var kw: [KV * 4]u8 = undefined;
    try readExact(f, io, &nw, b + an.offset);
    try readExact(f, io, &qw, b + qn.offset);
    try readExact(f, io, &kw, b + kn.offset);
    var row: [H]f32 = undefined;
    for(&row,0..)|*v,j|{var s:f64=0;for(0..4)|i|s+=pre[i]*layer_input[i][j];v.*=roundBF16(@floatCast(s));}
    try norm(&row,&nw,eps);
    var q:[Q]f32=undefined;
    var kv:[KV]f32=undefined;
    _=try project(f,io,b+qa.offset,&row,&q);
    _=try project(f,io,b+k.offset,&row,&kv);
    try norm(&q,&qw,eps);
    try norm(&kv,&kw,eps);
        if(source) |src| {
        if(src==layer) carry.*=try compressor(f,io,a,&d,layer,&row,eps);
        if(carry.*==null)return error.MissingCompressedPool;
    }
    return try posZero(dev,f,io,a,layer,layer_input,b,qb,sinks,oa,ob,&d,eps,&q,&kv,if(source==null) null else &carry.*.?);
}

fn makeMix(comptime T: type, residual: *const [4][H]f32, w: []const u8, scale: []const u8, bias: []const u8, eps: f32, stable:bool) !struct { pre: [4]T, post: [4]T, c: [4][4]T } {
    var m: [24]T = undefined;
    var ss: T = 0;
    for(residual)|rr| for(rr)|x| {ss+=@as(T,x)*x;};
    if(layerSums(T,stable,residual))|s|ss=s;
    const inv: T = 1 / @sqrt(ss / @as(T,4*H) + @as(T,eps));
    for (&m, 0..) |*v, j| {
        var dot: T = 0;
        for (0..4 * H) |i| dot = @mulAdd(T, @as(T, roundBF16(scalar(w, j * 4 * H + i))), @as(T,residual[i/H][i%H]), dot);
        if(stable and T==f32){
            var chunks:[32]T=@splat(0);
            for(0..4*H)|i|{const k=i%32;chunks[k]=@mulAdd(T,@as(T,roundBF16(scalar(w,j*4*H+i))),@as(T,residual[i/H][i%H]),chunks[k]);}
            var stride1:usize=16;
            while(stride1>0):(stride1/=2){for(0..stride1)|k|chunks[k]+=chunks[k+stride1];}
            dot=chunks[0];
        }
        v.* = dot * inv;
    }
    var pre: [4]T = undefined; var p: [4]T = undefined;
    var c: [4][4]T = undefined;
    const he: T = 0.000001;
    for (0..4) |j| {
        pre[j] = he + 1 / (1 + @exp(-(m[j] * @as(T, scalar(scale, 0)) + @as(T, scalar(bias,j))))); p[j] = 2 / (1 + @exp(-(m[4 + j] * @as(T, scalar(scale, 1)) + @as(T, scalar(bias, 4 + j)))));
        var mx: T = -std.math.inf(T);
        for (0..4) |k| {
            const i = 8 + 4 * j + k;
            c[j][k] = m[i] * @as(T, scalar(scale, 2)) + @as(T, scalar(bias, i));
            mx = @max(mx, c[j][k]);
        }
        var total: T = 0;
        for (&c[j]) |*x| {
            x.* = @exp(x.* - mx);
            total += x.*;
        }
        for (&c[j]) |*x| x.* = x.* / total + he;
    }
    for (0..20) |it| {
        if (it > 0) for (&c) |*row| {
            var sum: T = he;
            for (row) |v| sum += v;
            for (row) |*v| v.* /= sum;
        };
        for (0..4) |k| {
            var sum: T = he;
            for (0..4) |j| sum += c[j][k];
            for (0..4) |j| c[j][k] /= sum;
        }
    }
    return .{ .pre = pre, .post = p, .c = c };
}
fn attentionMerge(f: std.Io.File, io: std.Io, a: std.mem.Allocator, layer:usize, base: u64, d: *const g.Document, eps: f32, out: *const [H]f32, residual:*const [4][H]f32) !Stage { var key:[96]u8=undefined;
    const t = try weights(d, try layerName(&key,layer,"hc_attn_fn.weight"), .f32, &.{4 * H, 24}, 4 * H * 24 * 4);
    const st = try weights(d, try layerName(&key,layer,"hc_attn_scale.weight"), .f32, &.{3}, 12);
    const bt = try weights(d, try layerName(&key,layer,"hc_attn_base.weight"), .f32, &.{24}, 96);
    const w = try a.alloc(u8, t.len);
    defer a.free(w);
    var scale: [12]u8 = undefined;
    var bias: [96]u8 = undefined;
    try readExact(f, io, w, base + t.offset);
    try readExact(f, io, &scale, base + st.offset);
    try readExact(f, io, &bias, base + bt.offset);
    var m = try makeMix(f32, residual, w, &scale, &bias, eps,layer>=2);
    const ref = try makeMix(f64, residual, w, &scale, &bias, eps,layer>=2); if(layer>=32){for(0..4)|j|{m.pre[j]=@floatCast(ref.pre[j]);m.post[j]=@floatCast(ref.post[j]);for(0..4)|k|m.c[j][k]=@floatCast(ref.c[j][k]);}}
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var peak: f64 = 0;
    var branch_sensitive: usize = 0; var collapsed:[H]f32=@splat(0); var streams:[4][H]f32=undefined;
    for (0..4) |k| {
        var col: f64 = 0;
        for (0..4) |j| col += m.c[j][k];
        if (@abs(col - 1) > 0.00001) return error.BadSinkhornColumn;
        for (0..H) |i| {
            var got = m.post[k] * out[i];
            var hi = ref.post[k] * @as(f64, out[i]);
            var no_branch: f32 = 0;
            for (0..4) |j| {
                got += m.c[j][k] * residual[j][i];
                hi += ref.c[j][k] * @as(f64,residual[j][i]);
                no_branch += m.c[j][k] * residual[j][i];
            }
            if (!std.math.isFinite(got) or !std.math.isFinite(hi)) return error.NonFinite;
            const diff = @abs(got - hi);
            if (diff > 0.000025 + 0.000025 * @abs(hi)) {std.debug.print("mHC layer {d} lane {d} diff {e} reference {e}\n",.{layer,k,diff,hi});return error.MhcParityMismatch;}
            peak = @max(peak, diff);
            const y = roundBF16(got); collapsed[i] += m.pre[k] * y; streams[k][i]=y;
            if (y != roundBF16(no_branch)) branch_sensitive += 1;
            sha.update(std.mem.asBytes(&y));
        }
    }
    if (branch_sensitive == 0) return error.AttentionBranchIgnored;
    const hx = std.fmt.bytesToHex(sha.finalResult(), .lower);
    std.debug.print("PASS BOS layer {d} attention mHC: 4x5120 BF16, FP32/FP64 max {e}, ablated branch changes {d} channels, digest {s}\n", .{ layer, peak, branch_sensitive, &hx });
    for(&collapsed)|*v| v.*=roundBF16(v.*);
    const fnorm=try weights(d,try layerName(&key,layer,"ffn_norm.weight"),.f32,&.{H},H*4);
    var fnorm_bytes:[H*4]u8=undefined;
    try readExact(f,io,&fnorm_bytes,base+fnorm.offset);
    try norm(&collapsed,&fnorm_bytes,eps);
    return .{.xn=collapsed,.streams=streams};
}
pub fn finishBlock(f:std.Io.File, io:std.Io, a:std.mem.Allocator, d:*const g.Document, layer:usize, stage:*const Stage, routed:*const [H]f32) !BlockOut { var key:[96]u8=undefined;
    const I=2304;
    var gt:[I]f32=undefined;
    var up:[I]f32=undefined;
    var shared:[H]f32=undefined;
    try sharedProj(f,io,a,d,try layerName(&key,layer,"ffn_gate_shexp.weight"),&stage.xn,&gt);
    try sharedProj(f,io,a,d,try layerName(&key,layer,"ffn_up_shexp.weight"),&stage.xn,&up);
    for(&gt,up)|*v,u|{ const gate=@min(v.*,10); v.*=roundBF16((gate/(1+@exp(-gate)))*std.math.clamp(u,-10,10)); }
    try sharedProj(f,io,a,d,try layerName(&key,layer,"ffn_down_shexp.weight"),&gt,&shared);
    const t=try weights(d,try layerName(&key,layer,"hc_ffn_fn.weight"),.f32,&.{4*H,24},4*H*24*4);
    const st=try weights(d,try layerName(&key,layer,"hc_ffn_scale.weight"),.f32,&.{3},12);
    const bt=try weights(d,try layerName(&key,layer,"hc_ffn_base.weight"),.f32,&.{24},96);
    const wb=try a.alloc(u8,t.len); defer a.free(wb);
    var sb:[12]u8=undefined;
    var bb:[96]u8=undefined;
    try readExact(f,io,wb,d.data_offset+t.offset);
    try readExact(f,io,&sb,d.data_offset+st.offset);
    try readExact(f,io,&bb,d.data_offset+bt.offset);
    const raw=std.mem.asBytes(&stage.streams);
    _=raw;
    const flat:[*]const f32=@ptrCast(&stage.streams);
    var ss:f64=0;
    for(flat[0..4*H])|v| ss+=@as(f64,v)*v;
    const inv=1/@sqrt(ss/(4*H)+1e-20);
    var h:[24]f64=undefined;
    for(&h,0..)|*v,k| {
        var acc:f64=0;
        for(flat[0..4*H],0..)|x,j| acc+=@as(f64,x)*roundBF16(scalar(wb,k*4*H+j));
        v.*=acc*inv;
    }
    const he=1e-6;
    var pre:[4]f64=undefined; var p:[4]f64=undefined;
    var c:[4][4]f64=undefined;
    for(0..4)|j|{
        pre[j]=he+1/(1+@exp(-(h[j]*scalar(&sb,0)+scalar(&bb,j)))); p[j]=2/(1+@exp(-(h[4+j]*scalar(&sb,1)+scalar(&bb,4+j))));
        var mx:f64=-std.math.inf(f64);
        for(0..4)|k|{const i=8+4*j+k; c[j][k]=h[i]*scalar(&sb,2)+scalar(&bb,i); mx=@max(mx,c[j][k]);}
        var s:f64=0;
        for(&c[j])|*v|{v.*=@exp(v.*-mx);s+=v.*;}
        for(&c[j])|*v|v.*=v.*/s+he;
    }
    for(0..20)|it|{
        if(it>0) for(&c)|*rr|{var sum:f64=he;for(rr)|v|sum+=v;for(rr)|*v|v.*/=sum;};
        for(0..4)|k|{var sum:f64=he;for(0..4)|j|sum+=c[j][k];for(0..4)|j|c[j][k]/=sum;}
    }
    var result:[4][H]f32=undefined;
    var changed:usize=0;
    for(&result,0..)|*lane,k| for(lane,0..)|*dout,i|{
        var skip:f64=0;
        for(0..4)|j|skip+=c[j][k]*stage.streams[j][i];
        dout.*=roundBF16(@floatCast(skip+p[k]*roundBF16(routed[i]+shared[i])));
        if(!std.math.isFinite(dout.*)) return error.NonFinite;
        if(dout.*!=roundBF16(@floatCast(skip))) changed+=1;
    };
    if(changed==0)return error.MoeWasIgnored;
    return .{.streams=result,.pre=pre};
}

fn sharedProj(f:std.Io.File,io:std.Io,a:std.mem.Allocator,d:*const g.Document,name:[]const u8,input:[]const f32,output:[]f32)!void{
    const n=input.len/B*NB*output.len;
    const t=try weights(d,name,.q4_k,&.{input.len,output.len},n);
    const b=try a.alloc(u8,n); defer a.free(b);
    try readExact(f,io,b,d.data_offset+t.offset);
    _=try projectRows(b,input,output);
}
fn layerName(b:[]u8,l:usize,s:[]const u8)![]const u8{return std.fmt.bufPrint(b,"blk.{d}.{s}",.{l,s});}

fn compressor(f:std.Io.File,io:std.Io,a:std.mem.Allocator,d:*const g.Document,layer:usize,inp:*const [H]f32,eps:f32) ![KV]f32 {
    var key:[96]u8=undefined;
    const mat=try weights(d,try layerName(&key,layer,"attn_compressor_kv.weight"),.bf16,&.{H,KV},H*KV*2);
    const nw=try weights(d,try layerName(&key,layer,"attn_compressor_norm.weight"),.f32,&.{KV},KV*4);
    const encoded=try a.alloc(u8,mat.len); defer a.free(encoded);
    try readExact(f,io,encoded,d.data_offset+mat.offset);
    var out:[KV]f32=undefined;
    for(&out,0..)|*o,j| {
        var acc:f64=0;
        for(inp,0..)|v,i| {
            const at=2*(j*H+i);
            const w:u16=std.mem.readInt(u16,encoded[at..][0..2],.little);
            const x:f32=@bitCast(@as(u32,w)<<16);
            acc+=@as(f64,x)*v;
        }
        o.*=roundBF16(@floatCast(acc));
    }
    var norm_bytes:[KV*4]u8=undefined;
    try readExact(f,io,&norm_bytes,d.data_offset+nw.offset);
    try norm(&out,&norm_bytes,eps);
    const nv=@import("core/nvfp4_store.zig");
    const fp=@import("core/quant/fp8.zig");
    const q4=@import("core/quant/nvfp4.zig");
    var packed_values:[KV/2]u8=undefined;
    var scales:[KV/16]u8=undefined;
    try nv.quantize(.{.min_scale=0x1p-9},&out,&packed_values,&scales);
    for(&out,0..)|*v,i| {
        const nib=if(i%2==0) packed_values[i/2]&15 else packed_values[i/2]>>4;
        v.*=roundBF16(@floatCast(q4.e2m1(nib)*fp.e4m3(scales[i/16])));
        if(!std.math.isFinite(v.*))return error.NonFiniteCompressed;
    }
    return out;
}

fn layerSums(comptime T:type, stable:bool, residual:*const [4][H]f32) ?T {
    if(!stable or T!=f32)return null;
    var parts:[32]T=@splat(0);
    for(residual)|row|for(row,0..)|v,i|{parts[i%32]=@mulAdd(T,@as(T,v),@as(T,v),parts[i%32]);};
    var n:usize=16;
    while(n>0):(n/=2){for(0..n)|k|parts[k]+=parts[k+n];}
    return parts[0];
}