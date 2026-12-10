//! DS4.1 layer-0 first-position attention-input oracle on the exact encoded GGUF.
//! Site 1 normalizes embedding stream 0; it has no prior mHC state to collapse.
//! CPU reference: BF16 boundaries, Q4_K weights, no speculative path or GPU claims.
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
fn posZero(f: std.Io.File, io: std.Io, a: std.mem.Allocator, base: u64, qb: g.Tensor, sinks: g.Tensor, oa: g.Tensor, ob: g.Tensor, d: *const g.Document, eo: u64, eps: f32, q: *const [Q]f32, kv: *const [KV]f32) !void {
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
    var context: [64 * KV]f32 = undefined;
    for (0..64) |head| {
        const query: *const swa.Row = queries[head * KV ..][0..KV];
        const sink = scalar(&sink_bytes, head);
        const got = try swa.decode(query, cache, 0, sink, rotation);
        var dot: f64 = 0;
        for (query, kv) |x, y| dot += @as(f64, x) * y;
        const diff = dot / @sqrt(@as(f64, KV)) - sink;
        const mass = if (diff >= 0) 1 / (1 + @exp(-diff)) else @exp(diff) / (1 + @exp(diff));
        for (got, kv) |x, y| {
            const error_abs = @abs(@as(f64, x) - mass * y);
            if (error_abs > 0.00003 + 0.00003 * @abs(@as(f64, y))) return error.SingleTokenAttentionMismatch;
            largest = @max(largest, error_abs);
        }
        for (got, 0..) |x, j| context[head * KV + j] = roundBF16(x);
        sha.update(std.mem.asBytes(&got));
    }
    const hx = std.fmt.bytesToHex(sha.finalResult(), .lower);
    std.debug.print("PASS position-0 CPU SWA: 64x512 Q-B and 64 real sinks, FP32/FP64 Q-B error {e}, closed-form SWA error {e}, attention {s}\n", .{ qb_err, largest, &hx });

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
    try attentionMerge(f, io, a, base, d, eo, eps, &out);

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

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedCheckpointPath;
    const f = try std.Io.Dir.cwd().openFile(io, args[1], .{});
    defer f.close(io);
    if (try f.length(io) != exact_bytes) return error.UnexpectedCheckpointLength;
    const raw = try a.alloc(u8, 5 << 20);
    defer a.free(raw);
    try readExact(f, io, raw, 0);
    var d = try g.Document.parseDeepseek4Index(a, raw, exact_bytes, .{ .tensors = 1024, .metadata_entries = 256 });
    defer d.deinit();
    const b = d.data_offset;
    const eps: f32 = @floatCast(try (d.get("deepseek4.attention.layer_norm_rms_epsilon") orelse return error.MissingMetadata).float());
    if (eps != 1e-20) return error.UnexpectedModel;
    const bos = try (d.get("tokenizer.ggml.bos_token_id") orelse return error.MissingMetadata).unsigned();
    if (bos != 0) return error.UnexpectedModel;
    const e = try weights(&d, "token_embd.weight", .q4_k, &.{ H, V }, V * stride);
    const an = try weights(&d, "blk.0.attn_norm.weight", .f32, &.{H}, H * 4);
    const qa = try weights(&d, "blk.0.attn_q_a.weight", .q4_k, &.{ H, Q }, Q * stride);
    const qb = try weights(&d, "blk.0.attn_q_b.weight", .q4_k, &.{ Q, 64 * KV }, 64 * KV * (Q / B * NB));
    const oa = try weights(&d, "blk.0.attn_output_a.weight", .q4_k, &.{4096, 8192}, 8192 * (4096 / B * NB));
    const ob = try weights(&d, "blk.0.attn_output_b.weight", .q4_k, &.{8192, H}, H * (8192 / B * NB));
    const sinks = try weights(&d, "blk.0.attn_sinks.weight", .f32, &.{64}, 64 * 4);
    const k = try weights(&d, "blk.0.attn_kv.weight", .q4_k, &.{ H, KV }, KV * stride);
    const qn = try weights(&d, "blk.0.attn_q_a_norm.weight", .f32, &.{Q}, Q * 4);
    const kn = try weights(&d, "blk.0.attn_kv_a_norm.weight", .f32, &.{KV}, KV * 4);
    var nw: [H * 4]u8 = undefined;
    var qw: [Q * 4]u8 = undefined;
    var kw: [KV * 4]u8 = undefined;
    try readExact(f, io, &nw, b + an.offset);
    try readExact(f, io, &qw, b + qn.offset);
    try readExact(f, io, &kw, b + kn.offset);
    var row: [H]f32 = undefined;
    if (emb(f, io, b + e.offset, V, &row)) |_| return error.AcceptedInvalidToken else |err| if (err != error.InvalidToken) return err;
    var previous: ?[32]u8 = null;
    for ([_]u32{ 0, 42 }) |token| {
        try emb(f, io, b + e.offset, token, &row);
        try norm(&row, &nw, eps);
        var q: [Q]f32 = undefined;
        var kv: [KV]f32 = undefined;
        const q_err = try project(f, io, b + qa.offset, &row, &q);
        const kv_err = try project(f, io, b + k.offset, &row, &kv);
        try norm(&q, &qw, eps);
        try norm(&kv, &kw, eps);
        if (token == bos) try posZero(f, io, a, b, qb, sinks, oa, ob, &d, b + e.offset, eps, &q, &kv);
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update(std.mem.asBytes(&q));
        sha.update(std.mem.asBytes(&kv));
        const digest = sha.finalResult();
        if (previous) |last| if (std.mem.eql(u8, &last, &digest)) return error.TokenCollapsed;
        previous = digest;
        const hex = std.fmt.bytesToHex(digest, .lower);
        std.debug.print("PASS token {d}: embedding -> site-1 norm -> {d} Q-A + {d} KV channels -> separate norms, FP32/FP64 max errors {e}/{e}, output {s}\n", .{ token, Q, KV, q_err, kv_err, &hex });
    }
}

fn makeMix(comptime T: type, residual: *const [H]f32, w: []const u8, scale: []const u8, bias: []const u8, eps: f32) !struct { post: [4]T, c: [4][4]T } {
    var m: [24]T = undefined;
    var ss: T = 0;
    for (residual) |x| ss += @as(T, x) * @as(T, x);
    const inv: T = 1 / @sqrt(ss / @as(T, H) + @as(T, eps));
    for (&m, 0..) |*v, j| {
        var dot: T = 0;
        for (0..4 * H) |i| dot = @mulAdd(T, @as(T, scalar(w, j * 4 * H + i)), @as(T, residual[i % H]), dot);
        v.* = dot * inv;
    }
    var p: [4]T = undefined;
    var c: [4][4]T = undefined;
    const he: T = 0.000001;
    for (0..4) |j| {
        p[j] = 2 / (1 + @exp(-(m[4 + j] * @as(T, scalar(scale, 1)) + @as(T, scalar(bias, 4 + j)))));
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
    return .{ .post = p, .c = c };
}
fn attentionMerge(f: std.Io.File, io: std.Io, a: std.mem.Allocator, base: u64, d: *const g.Document, eo: u64, eps: f32, out: *const [H]f32) !void {
    const t = try weights(d, "blk.0.hc_attn_fn.weight", .f32, &.{4 * H, 24}, 4 * H * 24 * 4);
    const st = try weights(d, "blk.0.hc_attn_scale.weight", .f32, &.{3}, 12);
    const bt = try weights(d, "blk.0.hc_attn_base.weight", .f32, &.{24}, 96);
    const w = try a.alloc(u8, t.len);
    defer a.free(w);
    var scale: [12]u8 = undefined;
    var bias: [96]u8 = undefined;
    try readExact(f, io, w, base + t.offset);
    try readExact(f, io, &scale, base + st.offset);
    try readExact(f, io, &bias, base + bt.offset);
    var residual: [H]f32 = undefined;
    try emb(f, io, eo, 0, &residual);
    const m = try makeMix(f32, &residual, w, &scale, &bias, eps);
    const ref = try makeMix(f64, &residual, w, &scale, &bias, eps);
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var peak: f64 = 0;
    var branch_sensitive: usize = 0;
    for (0..4) |k| {
        var col: f64 = 0;
        for (0..4) |j| col += m.c[j][k];
        if (@abs(col - 1) > 0.00001) return error.BadSinkhornColumn;
        for (0..H) |i| {
            var got = m.post[k] * out[i];
            var hi = ref.post[k] * @as(f64, out[i]);
            var no_branch: f32 = 0;
            for (0..4) |j| {
                got += m.c[j][k] * residual[i];
                hi += ref.c[j][k] * @as(f64, residual[i]);
                no_branch += m.c[j][k] * residual[i];
            }
            if (!std.math.isFinite(got) or !std.math.isFinite(hi)) return error.NonFinite;
            const diff = @abs(got - hi);
            if (diff > 0.000025 + 0.000025 * @abs(hi)) return error.MhcParityMismatch;
            peak = @max(peak, diff);
            const y = roundBF16(got);
            if (y != roundBF16(no_branch)) branch_sensitive += 1;
            sha.update(std.mem.asBytes(&y));
        }
    }
    if (branch_sensitive < H) return error.AttentionBranchIgnored;
    const hx = std.fmt.bytesToHex(sha.finalResult(), .lower);
    std.debug.print("PASS BOS layer0 attention mHC: 4x5120 BF16, FP32/FP64 max {e}, ablated branch changes {d} channels, digest {s}\n", .{ peak, branch_sensitive, &hx });
}
