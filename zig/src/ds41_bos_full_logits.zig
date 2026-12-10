//! Native HIP checkpoint-to-MoE integration probe (layer 0, one text row).
const std = @import("std");
const gguf = @import("core/gguf.zig");
const vq = @import("families/deepseek_v41/vq_v2.zig");
const sparse = @import("families/deepseek_v41/vq_sparse_reader.zig");
const hip = @import("hip/runtime.zig");
const Context = @import("hip/context.zig").Context;
const Module = @import("hip/module.zig").Module;
const Function = @import("hip/module.zig").Function;
const Stream = @import("hip/stream.zig").Stream;
const Buffer = @import("hip/memory.zig").DeviceBuffer;
const gpu = @import("hip/launch.zig");
const W = 5120;
const M = 2304;
const E = 384;
const K = 6;

fn launch(f: Function, s: Stream, blocks: u32, threads: u32, values: anytype) !void {
    var a: gpu.Args = .{};
    inline for (values) |v| try a.add(v);
    try gpu.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = threads } }, s, &a);
}

fn readAt(f: std.Io.File, io: std.Io, dest: []u8, off: u64) !void {
    if (try f.readPositionalAll(io, dest, off) != dest.len) return error.TruncatedInput;
}

fn readTensor(a: std.mem.Allocator, io: std.Io, f: std.Io.File, d: *const gguf.Document, key: []const u8, kind: gguf.TensorKind, len: usize) ![]u8 {
    const t = d.getTensor(key) orelse return error.MissingTensor;
    if (t.kind != kind or t.len != len) return error.BadGeometry;
    const bytes = try a.alloc(u8, len);
    try readAt(f, io, bytes, d.data_offset + t.offset);
    return bytes;
}

fn weight(w: []const u8, i: usize) f64 {
    const raw = std.mem.readInt(u16, w[2 * i ..][0..2], .little);
    const x: f32 = @bitCast(@as(u32, raw) << 16);
    return x;
}

fn input(w: []const u8, targets: [K]u16) [W]f32 {
    var tmp: [W]f64 = @splat(0);
    for (targets, 0..) |id, rank| {
        const row = w[@as(usize, id) * W * 2 ..][0 .. W * 2];
        var norm: f64 = 0;
        for (0..W) |j| {
            const v = weight(row, j);
            norm += v * v;
        }
        const amp = @as(f64, @floatFromInt(16 - rank)) * 1.3 / norm;
        for (&tmp, 0..) |*v, j| v.* += weight(row, j) * amp;
    }
    var x: [W]f32 = undefined;
    for (&x, tmp) |*v, t| v.* = @floatCast(t);
    return x;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 5) return error.ExpectedCheckpointCodeObjectAndHipRuntime;
    const f = try std.Io.Dir.cwd().openFile(io, args[1], .{});
    defer f.close(io);
    const len = try f.length(io);
    const b = try a.alloc(u8, 5 << 20);
    try readAt(f, io, b, 0);
    var d = try gguf.Document.parseDeepseek4Index(a, b, 103_425_694_816, .{ .tensors = 1024, .metadata_entries = 256 });
    defer d.deinit();
    const scale: f32 = @floatCast(try (d.get("deepseek4.expert_weights_scale") orelse return error.MissingTensor).float());
    if (scale != 1.5) return error.BadGeometry;

    const obj = try std.Io.Dir.cwd().openFile(io, args[2], .{});
    defer obj.close(io);
    const obj_len = try obj.length(io);
    if (obj_len == 0 or obj_len > (32 << 20)) return error.BadCodeObject;
    const image = try a.alignedAlloc(u8, .@"8", @intCast(obj_len));
    try readAt(obj, io, image, 0);
    var r = try hip.Runtime.openPath(args[3]);
    defer r.close();
    if (try r.deviceCount() != 1) return error.ExpectedOneDevice;
    var ctx = try Context.init(&r, 0);
    defer ctx.deinit();
    var name: [256]u8 = undefined;
    if (std.mem.indexOf(u8, try ctx.name(&name), "8060S") == null) return error.WrongDevice;
    var mod = try Module.load(&r, image);
    defer mod.unload();
    const gate_f = try mod.function("tf_dsv41_backbone_gate_bf16");
    const route_f = try mod.function("tf_dsv41_route_select_backbone");
    const proj = try mod.function("tf_dsv41_vq_v2_project");
    const act = try mod.function("tf_dsv41_vq_v2_swiglu");
    const reduce = try mod.function("tf_dsv41_vq_v2_reduce6");
    var s = try Stream.init(&r);
    defer s.deinit(); const swaco=try std.Io.Dir.cwd().readFileAlloc(io,args[4],a,.limited(1<<20)); var swam=try Module.load(&r,swaco); defer swam.unload(); const dsw=@import("ds41_real_comp_swa.zig").Swa{.module=swam,.r=&r,.s=s};

    try verifyEmbeddings(f, io, &d, mod, s, &r);

    const sizes = [_]usize{ E*W*2, E*4, 1, W * 4, E * 4, K * 4, K * 4, M * 4, M * 4, M * 4, W * K * 4, W * 4 + 32, 2_064_912, 2_064_912, 2_070_544 };
    const dg, const db, const flags, const x, const logits, const ids, const coeff, const g, const u, const mid, const combined, const out, const sg, const su, const sd = blk: {
        var buffers: [sizes.len]Buffer = undefined;
        var count: usize = 0;
        errdefer for (buffers[0..count]) |*p| p.free();
        for (sizes, &buffers) |sz, *p| {
            p.* = try Buffer.alloc(&r, sz);
            count += 1;
        }
        break :blk buffers;
    };
    var cleanup = [_]Buffer{ dg, db, flags, x, logits, ids, coeff, g, u, mid, combined, out, sg, su, sd };
    defer for (&cleanup) |*p| p.free();
    try flags.upload(0, &.{0});
    const staging = try a.alloc(u8, sparse.max_projection_bytes);

    {
        const parts0=@import("ds41_stage0_comp_gpu_parts.zig");
        const parts1=@import("ds41_bos_comp_precise_block.zig");
        var prior:parts0.BlockOut=undefined;
        var key:[96]u8=undefined;
                const geometry=try @import("families/deepseek_v41/config.zig").Config.parseMetadata(a,@embedFile("families/deepseek_v41/fixtures/flash1017-config.json"));
        var carry:?[512]f32=null; for(0..40)|layer|{
            const ratio=geometry.compressRatio(@intCast(layer));
            if(ratio>2)return error.UnhandledRatio; const source:?usize=if(ratio==1) @intCast(geometry.kvSource(@intCast(layer)) orelse return error.MissingCompressedPool) else null;
            if(geometry.isEngram(@intCast(layer)) and layer!=1 and layer!=14)return error.EngramNotIntegrated;
        const bank=d.getTensor(try std.fmt.bufPrint(&key,"blk.{d}.ffn_exps_vq.blob",.{layer})) orelse return error.MissingTensor;
        if(bank.kind!=.ds41_vq_blob)return error.BadGeometry;
        const bank_base=d.data_offset+bank.offset;
        if(bank_base>=len)return error.Truncated;
        const gate=try readTensor(a,io,f,&d,try std.fmt.bufPrint(&key,"blk.{d}.ffn_gate_inp.weight",.{layer}),.bf16,E*W*2);
        defer a.free(gate);
        const bias=try readTensor(a,io,f,&d,try std.fmt.bufPrint(&key,"blk.{d}.exp_probs_b.bias",.{layer}),.f32,E*4);
        defer a.free(bias);
        try dg.upload(0,gate);
        try db.upload(0,bias);
        if(geometry.isEngram(@intCast(layer))) try @import("ds41_bos_engram_dual.zig").apply(f,io,a,&d,layer,&prior.streams); var stage0:parts0.Stage=undefined;
        var stage1:parts1.Stage=undefined;
        const row=if(layer==0) z:{stage0=try parts0.ffnInput(&dsw,init,args[1]);break :z stage0.xn;} else z:{stage1=try parts1.ffnInput(&dsw,f,io,a,&d,layer,&prior.streams,prior.pre,source,&carry);break :z stage1.xn;};
        try x.upload(0, std.mem.asBytes(&row));
        try launch(gate_f, s, 6, 64, .{ dg.base(), x.base(), logits.base(), @as(u32, 1) });
        try launch(route_f, s, 1, 256, .{ logits.base(), db.base(), db.base(), flags.base(), @as(c_int, 1), @as(c_int, K), scale, @as(f32, 1e-20), ids.base(), coeff.base(), @as(c_int, 0) });
        try s.synchronize();
        var raw_ids: [K]i32 = undefined;
        try ids.download(0, std.mem.asBytes(&raw_ids));
        var picks: [K]u16 = undefined;
        for (&picks, raw_ids) |*id, raw| id.* = std.math.cast(u16, raw) orelse return error.BadExpert;
        var scores:[E]f64=undefined;
        for(&scores,0..)|*sc,k| {
            var dot:f64=0;
            for(row,0..)|z,j| dot+=@as(f64,z)*weight(gate,k*W+j);
            const soft=if(dot>20) dot else @log(1+@exp(dot));
            const bb:f32=@bitCast(std.mem.readInt(u32,bias[k*4..][0..4],.little));
            sc.*=@sqrt(soft)+bb;
        }
        for(picks)|id| {
            var top:usize=0;
            for(scores,0..)|sc,k| if(sc>scores[top]) {top=k;};
            if(id!=top) return error.RouteParity;
            scores[top]=-std.math.inf(f64);
        }
        const reader = try sparse.Reader.init(f, io, len, bank_base, bank.len, @intCast(layer), picks);
        for (picks, 0..) |_, k| {
            for ([_]vq.Projection{ .gate, .up, .down }, [_]Buffer{ sg, su, sd }) |projection, dst| {
                const payload = try reader.readProjection(k, projection, staging);
                try dst.upload(0, payload);
            }
            try launch(proj, s, M / 64, 64, .{ sg.base(), @as(u32, M), @as(u32, W), x.base(), g.base() });
            try launch(proj, s, M / 64, 64, .{ su.base(), @as(u32, M), @as(u32, W), x.base(), u.base() });
            try launch(act, s, M / 64, 64, .{ g.base(), u.base(), mid.base(), @as(u32, M) });
            try launch(proj, s, W / 64, 64, .{ sd.base(), @as(u32, W), @as(u32, M), mid.base(), try combined.address(k * W * 4) });
            try s.synchronize();
        }
        try out.fill8(0xa5);
        try launch(reduce, s, W / 64, 64, .{ combined.base(), coeff.base(), out.base() });
        try s.synchronize();
        var bytes: [W * 4 + 32]u8 = undefined;
        try out.download(0, &bytes);
        if (!std.mem.allEqual(u8, bytes[W * 4 ..], 0xa5)) return error.Overrun;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes[0 .. W * 4], &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        var routed:[W]f32=undefined;
        for(&routed,0..)|*v,j| v.*=@bitCast(std.mem.readInt(u32,bytes[j*4..][0..4],.little));
        if(layer==0){
            prior=try parts0.finishBlock(f,io,a,&d,&stage0,&routed);

        } else {
            const b1=try parts1.finishBlock(f,io,a,&d,layer,&stage1,&routed); prior=.{.streams=b1.streams,.pre=b1.pre};
            var digest1:[32]u8=undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(&b1.streams),&digest1,.{});
            if(layer==1){const h=std.fmt.bytesToHex(digest1,.lower);if(!std.mem.eql(u8,&h,"80f8be0dcfcdd46b154e4cfd036559ad2f75cd010cbb9b79687196ac3622a12f"))return error.EarlyBaselineChanged;}
            std.debug.print("PASS consecutive BOS through layer {d}, compressed rows visible {d}: {x}\n",.{layer,if(ratio==0) 0 else 1/ratio,digest1});
        }
        for(0..W)|k| {const v:f32=@bitCast(std.mem.readInt(u32,bytes[k*4..][0..4],.little)); if(!std.math.isFinite(v)) return error.NonFinite; }
        std.debug.print("PASS layer {d} BOS attention+FFN norm -> native HIP route (CPU parity) + routed experts -> picks {any} -> output digest {s}\n", .{ layer, picks, &hex });
    }
try @import("ds41_bos_head.zig").run(f,io,a,&d,&prior.streams,prior.pre);
}

}
fn embeddingRows(f: std.Io.File, io: std.Io, d: *const gguf.Document, t: gguf.Tensor, ids: []const u32, output: []u8) !void {
    const stride = W / 256 * 144;
    if (t.kind != .q4_k or t.rank != 2 or t.shape[0] != W or t.shape[1] != 129280 or t.len != 129280 * stride)
        return error.BadGeometry;
    if (output.len != ids.len * stride) return error.BadGeometry;
    for (ids) |id| if (id >= t.shape[1]) return error.InvalidToken;
    for (ids, 0..) |id, i| try readAt(f, io, output[i * stride ..][0..stride], d.data_offset + t.offset + @as(usize, id) * stride);
}

fn verifyEmbeddings(f: std.Io.File, io: std.Io, d: *const gguf.Document, mod: Module, s: Stream, r: *const hip.Runtime) !void {
    const t = d.getTensor("token_embd.weight") orelse return error.MissingTensor;
    const ids = [4]u32{ 0, 1, 12345, 129279 };
    const stride = W / 256 * 144;
    var packed_rows: [ids.len * stride]u8 = undefined;
    try embeddingRows(f, io, d, t, &ids, &packed_rows);
    if (embeddingRows(f, io, d, t, &.{ 0, 1, 12345, 129280 }, &packed_rows)) |_| {
        return error.ExpectedInvalidToken;
    } else |err| if (err != error.InvalidToken) return err;
    var real: [ids.len * 4 * W]f32 = undefined;
    var ds = try Buffer.fromHost(r, &packed_rows);
    defer ds.free();
    var result = try Buffer.alloc(r, @sizeOf(@TypeOf(real)) + 32);
    defer result.free();
    try result.fill8(0xa5);
    const func = try mod.function("tf_dsv41_q4k_embed_expand4");
    var a: gpu.Args = .{};
    try a.add(ds.base());
    try a.add(result.base());
    try a.add(@as(u32, ids.len));
    try gpu.launch(func, .{ .grid = .{ .x = W / 64, .y = ids.len }, .block = .{ .x = 64 } }, s, &a);
    try s.synchronize();
    try result.download(0, std.mem.asBytes(&real));
    var guard: [32]u8 = undefined;
    try result.download(@sizeOf(@TypeOf(real)), &guard);
    if (!std.mem.allEqual(u8, &guard, 0xa5)) return error.Overrun;
    for (0..ids.len) |row| {
        var want: [W]f32 = undefined;
        for (0..W / 256) |block| try gguf.affine.decodeBlock(.q4_k, packed_rows[row * stride + block * 144 ..][0..144], want[block * 256 ..][0..256]);
        for (0..4) |lane| {
            for (want, real[(row * 4 + lane) * W ..][0..W]) |cpu, gpu_value|
                if (!std.math.isFinite(cpu) or @as(u32, @bitCast(cpu)) != @as(u32, @bitCast(gpu_value))) {
                    if (cpu != 0 or gpu_value != 0) return error.EmbeddingMismatch;
                };
        }
    }
    std.debug.print("PASS native Q4_K embedding and four HC lanes for {any}: {d} values equal CPU; invalid ID rejected\n", .{ ids, real.len });
}
