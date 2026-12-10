//! Warm-path TensorFold HIP worker for DeepSeek-V4.1-Flash-1017 lecore VQ GGUF.
//! Serving path only: GPU projections, attention, routing, routed experts, output head.
//! BF16 rounding points are identical to ds41_seq_block_fast/stage0_fast (the verified oracle),
//! so the token stream matches the bring-up worker; only the CPU reference checks are gone.
//!
//! Usage:
//!   ds41-serve.exe MODEL.gguf SEQ.co HIPDLL SWA.co TOKENIZER.json MAXTOKENS Q4.co < prompt
//! Prompt text on stdin, generated text on stdout, diagnostics on stderr.
const std = @import("std");
const g = @import("core/gguf.zig");
const tokmod = @import("core/tokenizer/tokenizer.zig");
const Cfg = @import("families/deepseek_v41/config.zig").Config;
const vq = @import("families/deepseek_v41/vq_v2.zig");
const sparse = @import("families/deepseek_v41/vq_sparse_reader.zig");
const swao = @import("families/deepseek_v41/hip_swa_oracle.zig");
const en = @import("ds41_seq_engram.zig");
const hip = @import("hip/runtime.zig");
const Context = @import("hip/context.zig").Context;
const Module = @import("hip/module.zig").Module;
const Function = @import("hip/module.zig").Function;
const Stream = @import("hip/stream.zig").Stream;
const Buffer = @import("hip/memory.zig").DeviceBuffer;
const gpu = @import("hip/launch.zig");

const H = 5120;
const Q = 1280;
const KV = 512;
const V = 129280;
const BB = 256;
const NB = 144;
const stride = H / BB * NB;
const E = 384;
const K = 6;
const MID = 2304;
const MAXPOS = 512;
const exact_bytes = 103_425_694_816;
const Row = swao.Row;
const Rot = swao.Rotary;
const oaGroupBytes = (4096 / BB * NB) * 1024;

const LayerW = struct {
    qa: Buffer,
    qb: Buffer,
    kv: Buffer,
    oa: Buffer,
    ob: Buffer,
    sg: Buffer,
    su: Buffer,
    sd: Buffer,
    gate: Buffer,
    bias: Buffer,
    an: []u8,
    qn: []u8,
    kn: []u8,
    fnr: []u8,
    sinks: []u8,
    hc_a: []u8,
    hc_as: []u8,
    hc_ab: []u8,
    hc_f: []u8,
    hc_fs: []u8,
    hc_fb: []u8,
    bank_base: u64,
    bank_len: usize,
    comp_kv: ?Buffer = null,
    comp_gate: ?Buffer = null,
    comp_norm: ?[]u8 = null,
};

const State = struct {
    ring: [40][swao.ring_rows]Row = undefined,
    written: [40]usize = @splat(0),
    compressed: [4][MAXPOS]Row = undefined,
    groups: [4]usize = @splat(0),
    pending: [4][2]Row = undefined,

    fn reset(s: *State) void {
        s.written = @splat(0);
        s.groups = @splat(0);
    }
    fn appendWindow(s: *State, l: usize, pos: usize, key: Row) ![]const Row {
        if (l >= s.written.len or pos >= MAXPOS or s.written[l] != pos) return error.NonconsecutiveWindow;
        s.ring[l][pos % swao.ring_rows] = key;
        s.written[l] += 1;
        return &s.ring[l];
    }
};

const win = struct {
    extern "kernel32" fn QueryPerformanceCounter(*i64) callconv(.winapi) i32;
    extern "kernel32" fn QueryPerformanceFrequency(*i64) callconv(.winapi) i32;
};
var qpc_freq: i64 = 0;
fn nowMs() i64 {
    if (qpc_freq == 0) _ = win.QueryPerformanceFrequency(&qpc_freq);
    var ctr: i64 = 0;
    _ = win.QueryPerformanceCounter(&ctr);
    return @divTrunc(ctr * 1000, qpc_freq);
}

fn readExact(f: std.Io.File, io: std.Io, data: []u8, offset: u64) !void {
    if (try f.readPositionalAll(io, data, offset) != data.len) return error.TruncatedInput;
}
fn tensor(d: *const g.Document, key: []const u8, kind: g.TensorKind, shape: []const u64, size: usize) !g.Tensor {
    const t = d.getTensor(key) orelse return error.MissingTensor;
    if (t.kind != kind or t.rank != shape.len or t.len != size or !std.mem.eql(u64, t.shape[0..t.rank], shape)) return error.BadTensorGeometry;
    return t;
}
fn scalar(b: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, b[i * 4 ..][0..4], .little));
}
fn roundBF16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}
fn norm(row: []f32, w: []const u8, eps: f32) !void {
    var ss: f64 = 0;
    for (row) |x| ss += @as(f64, x) * x;
    const inv: f32 = @floatCast(1 / @sqrt(ss / @as(f64, @floatFromInt(row.len)) + eps));
    for (row, 0..) |*v, i| v.* = roundBF16(v.* * inv * scalar(w, i));
}
fn emb(f: std.Io.File, io: std.Io, base: u64, token: u32, out: *[H]f32) !void {
    if (token >= V) return error.InvalidToken;
    var encoded: [stride]u8 = undefined;
    try readExact(f, io, &encoded, base + @as(u64, token) * stride);
    for (0..H / BB) |j| try g.affine.decodeBlock(.q4_k, encoded[j * NB ..][0..NB], out[j * BB ..][0..BB]);
    for (out) |*x| x.* = roundBF16(x.*);
}
fn rotation(c: *const Cfg, pos: usize, compressed: bool) Rot {
    const d: f64 = @floatFromInt(c.rope_dim);
    const base = if (compressed) c.rope.compress_theta else c.rope.theta;
    const corrected = struct {
        fn at(dim: f64, o: f64, b: f64, rot: f64) f64 {
            return dim * @log(o / (rot * 2 * std.math.pi)) / (2 * @log(b));
        }
    }.at;
    const orig: f64 = @floatFromInt(c.rope.original_max_positions);
    const use_yarn = compressed and c.rope.yarn and orig > 0;
    const low = if (use_yarn) @max(@floor(corrected(d, orig, base, c.rope.beta_fast)), 0) else 0;
    const high = if (use_yarn) @min(@ceil(corrected(d, orig, base, c.rope.beta_slow)), d - 1) else 1;
    var table: Rot = undefined;
    for (0..32) |i| {
        const k: f32 = @floatFromInt(i);
        var fx = 1 / std.math.pow(f32, @floatCast(base), 2 * k / @as(f32, @floatCast(d)));
        if (use_yarn) {
            const ramp = std.math.clamp((k - @as(f32, @floatCast(low))) / @as(f32, @floatCast(@max(high - low, 1e-3))), 0, 1);
            fx = fx / @as(f32, @floatCast(c.rope.factor)) * ramp + fx * (1 - ramp);
        }
        const p = @as(f32, @floatFromInt(pos)) * fx;
        table[i] = @cos(p);
        table[32 + i] = @sin(p);
    }
    return table;
}

const Gpu = struct {
    r: hip.Runtime,
    ctx: Context,
    s: Stream,
    gate_f: Function,
    route_f: Function,
    proj: Function,
    act: Function,
    reduce: Function,
    q4: Function,
    swa: Function,

    fn init(alloc: std.mem.Allocator, io: std.Io, dll: []const u8, seq_co: []const u8, swa_co: []const u8) !Gpu {
        var r = try hip.Runtime.openPath(dll);
        errdefer r.close();
        var ctx = try Context.init(&r, 0);
        var name: [256]u8 = undefined;
        std.debug.print("GPU: {s}\n", .{try ctx.name(&name)});
        const s = try Stream.init(&r);
        const seq = try std.Io.Dir.cwd().readFileAlloc(io, seq_co, alloc, .limited(64 << 20));
        defer alloc.free(seq);
        const swac = try std.Io.Dir.cwd().readFileAlloc(io, swa_co, alloc, .limited(16 << 20));
        defer alloc.free(swac);
        const mod = try Module.load(&r, seq);
        const smod = try Module.load(&r, swac);
        return .{
            .r = r,
            .ctx = ctx,
            .s = s,
            .gate_f = try mod.function("tf_dsv41_backbone_gate_bf16"),
            .route_f = try mod.function("tf_dsv41_route_select_backbone"),
            .proj = try mod.function("tf_dsv41_vq_v2_project"),
            .act = try mod.function("tf_dsv41_vq_v2_swiglu"),
            .reduce = try mod.function("tf_dsv41_vq_v2_reduce6"),
            .q4 = try mod.function("tf_ds41_q4k_wave"),
            .swa = try smod.function("tf_dsv41_swa_dense_f32"),
        };
    }
};

fn launchQ4At(gp: *Gpu, waddr: u64, x: []const f32, y: []f32) !void {
    var dx = try Buffer.fromHost(&gp.r, std.mem.sliceAsBytes(x));
    defer dx.free();
    var dy = try Buffer.alloc(&gp.r, y.len * 4);
    defer dy.free();
    var args: gpu.Args = .{};
    try args.add(waddr);
    try args.add(dx.base());
    try args.add(dy.base());
    try args.add(@as(u32, @intCast(x.len)));
    try args.add(@as(u32, @intCast(y.len)));
    try gpu.launch(gp.q4, .{ .grid = .{ .x = @intCast((y.len + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &args);
    try gp.s.synchronize();
    try dy.download(0, std.mem.sliceAsBytes(y));
}
fn launchQ4(gp: *Gpu, w: Buffer, x: []const f32, y: []f32) !void {
    try launchQ4At(gp, w.base(), x, y);
}

const ExpCache = struct {
    map: std.AutoHashMapUnmanaged(u64, *Buffer) = .empty,
    order: std.ArrayListUnmanaged(u64) = .empty,
    bytes: usize = 0,
    limit: usize,

    fn get(c: *ExpCache, a: std.mem.Allocator, gp: *Gpu, key: u64, payload: []const u8) !*Buffer {
        if (c.map.get(key)) |b| return b;
        const b = try a.create(Buffer);
        errdefer a.destroy(b);
        b.* = try Buffer.fromHost(&gp.r, payload);
        try c.map.put(a, key, b);
        try c.order.append(a, key);
        c.bytes += payload.len;
        while (c.bytes > c.limit and c.order.items.len > 8) {
            const old = c.order.orderedRemove(0);
            if (c.map.fetchRemove(old)) |kv| {
                c.bytes -= kv.value.len;
                kv.value.free();
                a.destroy(kv.value);
            }
        }
        return b;
    }
};

fn layerNames(buf: []u8, l: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ l, suffix });
}
fn readAlloc(a: std.mem.Allocator, f: std.Io.File, io: std.Io, off: u64, len: usize) ![]u8 {
    const buf = try a.alloc(u8, len);
    errdefer a.free(buf);
    try readExact(f, io, buf, off);
    return buf;
}
fn uploadQ4(a: std.mem.Allocator, f: std.Io.File, io: std.Io, gp: *Gpu, off: u64, len: usize) !Buffer {
    const buf = try readAlloc(a, f, io, off, len);
    defer a.free(buf);
    return Buffer.fromHost(&gp.r, buf);
}

fn loadLayer(a: std.mem.Allocator, f: std.Io.File, io: std.Io, d: *const g.Document, gp: *Gpu, l: usize, c: *const Cfg) !LayerW {
    var key: [96]u8 = undefined;
    const b = d.data_offset;
    const qa = try tensor(d, try layerNames(&key, l, "attn_q_a.weight"), .q4_k, &.{ H, Q }, Q * stride);
    const qb = try tensor(d, try layerNames(&key, l, "attn_q_b.weight"), .q4_k, &.{ Q, 64 * KV }, 64 * KV * (Q / BB * NB));
    const kvt = try tensor(d, try layerNames(&key, l, "attn_kv.weight"), .q4_k, &.{ H, KV }, KV * stride);
    const oat = try tensor(d, try layerNames(&key, l, "attn_output_a.weight"), .q4_k, &.{ 4096, 8192 }, 8192 * (4096 / BB * NB));
    const obt = try tensor(d, try layerNames(&key, l, "attn_output_b.weight"), .q4_k, &.{ 8192, H }, H * (8192 / BB * NB));
    const sgt = try tensor(d, try layerNames(&key, l, "ffn_gate_shexp.weight"), .q4_k, &.{ H, MID }, MID * stride);
    const sut = try tensor(d, try layerNames(&key, l, "ffn_up_shexp.weight"), .q4_k, &.{ H, MID }, MID * stride);
    const sdt = try tensor(d, try layerNames(&key, l, "ffn_down_shexp.weight"), .q4_k, &.{ MID, H }, H * (MID / BB * NB));
    const gatet = try tensor(d, try layerNames(&key, l, "ffn_gate_inp.weight"), .bf16, &.{ E, H }, E * H * 2);
    const bank = d.getTensor(try layerNames(&key, l, "ffn_exps_vq.blob")) orelse return error.MissingTensor;
    if (bank.kind != .ds41_vq_blob) return error.BadTensorGeometry;

    const an = try tensor(d, try layerNames(&key, l, "attn_norm.weight"), .f32, &.{H}, H * 4);
    const qn = try tensor(d, try layerNames(&key, l, "attn_q_a_norm.weight"), .f32, &.{Q}, Q * 4);
    const kn = try tensor(d, try layerNames(&key, l, "attn_kv_a_norm.weight"), .f32, &.{KV}, KV * 4);
    const fnr = try tensor(d, try layerNames(&key, l, "ffn_norm.weight"), .f32, &.{H}, H * 4);
    const sinkt = try tensor(d, try layerNames(&key, l, "attn_sinks.weight"), .f32, &.{64}, 64 * 4);
    const hca = try tensor(d, try layerNames(&key, l, "hc_attn_fn.weight"), .f32, &.{ 4 * H, 24 }, 4 * H * 24 * 4);
    const hcas = try tensor(d, try layerNames(&key, l, "hc_attn_scale.weight"), .f32, &.{3}, 12);
    const hcab = try tensor(d, try layerNames(&key, l, "hc_attn_base.weight"), .f32, &.{24}, 96);
    const hcf = try tensor(d, try layerNames(&key, l, "hc_ffn_fn.weight"), .f32, &.{ 4 * H, 24 }, 4 * H * 24 * 4);
    const hcfs = try tensor(d, try layerNames(&key, l, "hc_ffn_scale.weight"), .f32, &.{3}, 12);
    const hcfb = try tensor(d, try layerNames(&key, l, "hc_ffn_base.weight"), .f32, &.{24}, 96);

    var lw: LayerW = .{
        .qa = try uploadQ4(a, f, io, gp, b + qa.offset, qa.len),
        .qb = try uploadQ4(a, f, io, gp, b + qb.offset, qb.len),
        .kv = try uploadQ4(a, f, io, gp, b + kvt.offset, kvt.len),
        .oa = try uploadQ4(a, f, io, gp, b + oat.offset, oat.len),
        .ob = try uploadQ4(a, f, io, gp, b + obt.offset, obt.len),
        .sg = try uploadQ4(a, f, io, gp, b + sgt.offset, sgt.len),
        .su = try uploadQ4(a, f, io, gp, b + sut.offset, sut.len),
        .sd = try uploadQ4(a, f, io, gp, b + sdt.offset, sdt.len),
        .gate = blk: {
            const bytes = try readAlloc(a, f, io, b + gatet.offset, gatet.len);
            defer a.free(bytes);
            break :blk try Buffer.fromHost(&gp.r, bytes);
        },
        .bias = blk: {
            const biast = try tensor(d, try layerNames(&key, l, "exp_probs_b.bias"), .f32, &.{E}, E * 4);
            const bytes = try readAlloc(a, f, io, b + biast.offset, biast.len);
            defer a.free(bytes);
            break :blk try Buffer.fromHost(&gp.r, bytes);
        },
        .an = try readAlloc(a, f, io, b + an.offset, an.len),
        .qn = try readAlloc(a, f, io, b + qn.offset, qn.len),
        .kn = try readAlloc(a, f, io, b + kn.offset, kn.len),
        .fnr = try readAlloc(a, f, io, b + fnr.offset, fnr.len),
        .sinks = try readAlloc(a, f, io, b + sinkt.offset, sinkt.len),
        .hc_a = try readAlloc(a, f, io, b + hca.offset, hca.len),
        .hc_as = try readAlloc(a, f, io, b + hcas.offset, hcas.len),
        .hc_ab = try readAlloc(a, f, io, b + hcab.offset, hcab.len),
        .hc_f = try readAlloc(a, f, io, b + hcf.offset, hcf.len),
        .hc_fs = try readAlloc(a, f, io, b + hcfs.offset, hcfs.len),
        .hc_fb = try readAlloc(a, f, io, b + hcfb.offset, hcfb.len),
        .bank_base = b + bank.offset,
        .bank_len = bank.len,
    };
    const ratio = c.compressRatio(@intCast(l));
    const kvsrc = c.kvSource(@intCast(l));
    if (ratio != 0 and kvsrc != null and kvsrc.? == @as(u32, @intCast(l))) {
        const ckv = try tensor(d, try layerNames(&key, l, "attn_compressor_kv.weight"), .bf16, &.{ H, KV }, H * KV * 2);
        lw.comp_kv = blk: {
            const bytes = try readAlloc(a, f, io, b + ckv.offset, ckv.len);
            defer a.free(bytes);
            break :blk try Buffer.fromHost(&gp.r, bytes);
        };
        if (ratio == 2) {
            const cg = try tensor(d, try layerNames(&key, l, "attn_compressor_gate.weight"), .bf16, &.{ H, KV }, H * KV * 2);
            lw.comp_gate = blk: {
                const bytes = try readAlloc(a, f, io, b + cg.offset, cg.len);
                defer a.free(bytes);
                break :blk try Buffer.fromHost(&gp.r, bytes);
            };
        }
        const cn = try tensor(d, try layerNames(&key, l, "attn_compressor_norm.weight"), .f32, &.{KV}, KV * 4);
        lw.comp_norm = try readAlloc(a, f, io, b + cn.offset, cn.len);
    }
    return lw;
}

fn attn(gp: *Gpu, state: *State, c: *const Cfg, l: usize, pos: usize, queries: *[64 * KV]f32, kv: *const Row, sinks: []const u8, comp: []const Row, context: *[64 * KV]f32) !void {
    const rot = rotation(c, pos, c.compressRatio(@intCast(l)) != 0);
    for (0..64) |i| swao.rotateTail(queries[i * 512 ..][0..512], rot, false);
    var key = kv.*;
    swao.rotateTail(&key, rot, false);
    const cache = try state.appendWindow(l, pos, key);
    var dq = try Buffer.fromHost(&gp.r, std.mem.sliceAsBytes(queries));
    defer dq.free();
    var dk = try Buffer.alloc(&gp.r, swao.ring_rows * 512 * 4);
    defer dk.free();
    const first = pos -| (swao.window - 1);
    for (first..pos + 1) |i| try dk.upload((i % swao.ring_rows) * 512 * 4, std.mem.asBytes(&cache[i % swao.ring_rows]));
    var ds = try Buffer.fromHost(&gp.r, sinks[0..256]);
    defer ds.free();
    var dr = try Buffer.fromHost(&gp.r, std.mem.asBytes(&rot));
    defer dr.free();
    var dc = try Buffer.alloc(&gp.r, @max(comp.len, 1) * 512 * 4);
    defer dc.free();
    if (comp.len > 0) try dc.upload(0, std.mem.sliceAsBytes(comp));
    var dst = try Buffer.alloc(&gp.r, 64 * KV * 4);
    defer dst.free();
    var args: gpu.Args = .{};
    try args.add(dq.base());
    try args.add(dk.base());
    try args.add(ds.base());
    try args.add(dr.base());
    try args.add(@as(c_int, @intCast(pos)));
    try args.add(dst.base());
    try args.add(dc.base());
    try args.add(@as(c_int, @intCast(comp.len)));
    try gpu.launch(gp.swa, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, gp.s, &args);
    try gp.s.synchronize();
    try dst.download(0, std.mem.sliceAsBytes(context));
    for (context) |*v| v.* = roundBF16(v.*);
}

fn project(gp: *Gpu, w: Buffer, x: *const [H]f32, out: []f32) !void {
    try launchQ4(gp, w, x, out);
    for (out) |*v| v.* = roundBF16(v.*);
}
fn oaOb(gp: *Gpu, lw: *const LayerW, context: *const [64 * KV]f32, out: *[H]f32) !void {
    var midv: [8192]f32 = undefined;
    for (0..8) |i| {
        try launchQ4At(gp, try lw.oa.address(i * oaGroupBytes), context[i * 4096 ..][0..4096], midv[i * 1024 ..][0..1024]);
        for (midv[i * 1024 ..][0..1024]) |*v| v.* = roundBF16(v.*);
    }
    try launchQ4(gp, lw.ob, &midv, out);
    for (out) |*v| v.* = roundBF16(v.*);
}

fn makeMix(comptime T: type, residual: *const [4][H]f32, w: []const u8, scale: []const u8, bias: []const u8, eps: f32, stable: bool) !struct { pre: [4]T, post: [4]T, c: [4][4]T } {
    var m: [24]T = undefined;
    var ss: T = 0;
    if (stable and T == f32) {
        var parts: [32]T = @splat(0);
        for (residual) |row| {
            for (row, 0..) |v, i| parts[i % 32] = @mulAdd(T, @as(T, v), @as(T, v), parts[i % 32]);
        }
        var n: usize = 16;
        while (n > 0) {
            for (0..n) |k| parts[k] += parts[k + n];
            n /= 2;
        }
        ss = parts[0];
    } else {
        for (residual) |rr| {
            for (rr) |x| ss += @as(T, x) * x;
        }
    }
    const inv: T = 1 / @sqrt(ss / @as(T, 4 * H) + @as(T, eps));
    for (&m, 0..) |*v, j| {
        var dot: T = 0;
        if (stable and T == f32) {
            var chunks: [32]T = @splat(0);
            for (0..4 * H) |i| chunks[i % 32] = @mulAdd(T, @as(T, roundBF16(scalar(w, j * 4 * H + i))), @as(T, residual[i / H][i % H]), chunks[i % 32]);
            var s1: usize = 16;
            while (s1 > 0) {
                for (0..s1) |k| chunks[k] += chunks[k + s1];
                s1 /= 2;
            }
            dot = chunks[0];
        } else {
            for (0..4 * H) |i| dot = @mulAdd(T, @as(T, roundBF16(scalar(w, j * 4 * H + i))), @as(T, residual[i / H][i % H]), dot);
        }
        v.* = dot * inv;
    }
    var pre: [4]T = undefined;
    var p: [4]T = undefined;
    var c: [4][4]T = undefined;
    const he: T = 0.000001;
    for (0..4) |j| {
        pre[j] = he + 1 / (1 + @exp(-(m[j] * @as(T, scalar(scale, 0)) + @as(T, scalar(bias, j)))));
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
    return .{ .pre = pre, .post = p, .c = c };
}

fn compressProject(f: std.Io.File, io: std.Io, a: std.mem.Allocator, mat: Buffer, inp: *const [H]f32) !Row {
    _ = f;
    _ = io;
    const enc = try a.alloc(u8, H * KV * 2);
    defer a.free(enc);
    try mat.download(0, enc);
    var out: Row = undefined;
    for (&out, 0..) |*o, j| {
        var acc: f64 = 0;
        for (inp, 0..) |v, i| {
            const w16 = std.mem.readInt(u16, enc[2 * (j * H + i) ..][0..2], .little);
            const x: f32 = @bitCast(@as(u32, w16) << 16);
            acc += @as(f64, x) * v;
        }
        o.* = @floatCast(acc);
    }
    return out;
}

fn compressor(f: std.Io.File, io: std.Io, a: std.mem.Allocator, lw: *const LayerW, c: *const Cfg, inp: *const [H]f32, eps: f32, state: *State, slot: usize, pos: usize, ratio: usize) !void {
    const group = pos / ratio;
    if (state.groups[slot] != group or group >= MAXPOS) return error.NonconsecutiveCompressor;
    var out = try compressProject(f, io, a, lw.comp_kv.?, inp);
    if (ratio == 2) {
        const gates = try compressProject(f, io, a, lw.comp_gate.?, inp);
        if (pos % 2 == 0) {
            state.pending[slot] = .{ out, gates };
            return;
        }
        const prev = &state.pending[slot];
        for (&out, gates, prev[0], prev[1]) |*v, gate, other, oldgate| {
            const m = @max(gate, oldgate);
            const wa = @exp(gate - m);
            const wb = @exp(oldgate - m);
            v.* = roundBF16((wa * v.* + wb * other) / (wa + wb));
        }
    } else {
        for (&out) |*v| v.* = roundBF16(v.*);
    }
    try norm(&out, lw.comp_norm.?, eps);
    swao.rotateTail(&out, rotation(c, group * ratio, true), false);
    const nv = @import("core/nvfp4_store.zig");
    const fp8 = @import("core/quant/fp8.zig");
    const nvq = @import("core/quant/nvfp4.zig");
    var packed_values: [KV / 2]u8 = undefined;
    var scales: [KV / 16]u8 = undefined;
    try nv.quantize(.{ .min_scale = 0x1p-9 }, &out, &packed_values, &scales);
    for (&out, 0..) |*v, i| {
        const nib = if (i % 2 == 0) packed_values[i / 2] & 15 else packed_values[i / 2] >> 4;
        v.* = roundBF16(@floatCast(nvq.e2m1(nib) * fp8.e4m3(scales[i / 16])));
    }
    state.compressed[slot][group] = out;
    state.groups[slot] += 1;
}

const Stage = struct { xn: [H]f32, streams: [4][H]f32 };
const BlockOut = struct { streams: [4][H]f32, pre: [4]f64 };

fn attnMerge(l: usize, out: *const [H]f32, residual: *const [4][H]f32, lw: *const LayerW, eps: f32) !Stage {
    const m = try makeMix(f32, residual, lw.hc_a, lw.hc_as, lw.hc_ab, eps, l >= 2);
    var collapsed: [H]f32 = @splat(0);
    var streams: [4][H]f32 = undefined;
    for (0..4) |k| {
        for (0..H) |i| {
            var got = m.post[k] * out[i];
            for (0..4) |j| got += m.c[j][k] * residual[j][i];
            const y = roundBF16(got);
            collapsed[i] += m.pre[k] * y;
            streams[k][i] = y;
        }
    }
    for (&collapsed) |*v| v.* = roundBF16(v.*);
    try norm(&collapsed, lw.fnr, eps);
    return .{ .xn = collapsed, .streams = streams };
}

fn finishBlock(lw: *const LayerW, gp: *Gpu, stage: *const Stage, routed: *const [H]f32) !BlockOut {
    var gt: [MID]f32 = undefined;
    var up: [MID]f32 = undefined;
    var shared: [H]f32 = undefined;
    try project(gp, lw.sg, &stage.xn, &gt);
    try project(gp, lw.su, &stage.xn, &up);
    for (&gt, up) |*v, u| {
        const gate = @min(v.*, 10);
        v.* = roundBF16((gate / (1 + @exp(-gate))) * std.math.clamp(u, -10, 10));
    }
    try launchQ4(gp, lw.sd, &gt, &shared);
    for (&shared) |*v| v.* = roundBF16(v.*);
    const flat: [*]const f32 = @ptrCast(&stage.streams);
    var ss: f64 = 0;
    for (flat[0 .. 4 * H]) |v| ss += @as(f64, v) * v;
    const inv = 1 / @sqrt(ss / (4 * H) + 1e-20);
    var h: [24]f64 = undefined;
    for (&h, 0..) |*v, k| {
        var acc: f64 = 0;
        for (flat[0 .. 4 * H], 0..) |x, j| acc += @as(f64, x) * roundBF16(scalar(lw.hc_f, k * 4 * H + j));
        v.* = acc * inv;
    }
    const he = 1e-6;
    var pre: [4]f64 = undefined;
    var p: [4]f64 = undefined;
    var c: [4][4]f64 = undefined;
    for (0..4) |j| {
        pre[j] = he + 1 / (1 + @exp(-(h[j] * scalar(lw.hc_fs, 0) + scalar(lw.hc_fb, j))));
        p[j] = 2 / (1 + @exp(-(h[4 + j] * scalar(lw.hc_fs, 1) + scalar(lw.hc_fb, 4 + j))));
        var mx: f64 = -std.math.inf(f64);
        for (0..4) |k| {
            const i = 8 + 4 * j + k;
            c[j][k] = h[i] * scalar(lw.hc_fs, 2) + scalar(lw.hc_fb, i);
            mx = @max(mx, c[j][k]);
        }
        var s: f64 = 0;
        for (&c[j]) |*v| {
            v.* = @exp(v.* - mx);
            s += v.*;
        }
        for (&c[j]) |*v| v.* = v.* / s + he;
    }
    for (0..20) |it| {
        if (it > 0) for (&c) |*rr| {
            var sum: f64 = he;
            for (rr) |v| sum += v;
            for (rr) |*v| v.* /= sum;
        };
        for (0..4) |k| {
            var sum: f64 = he;
            for (0..4) |j| sum += c[j][k];
            for (0..4) |j| c[j][k] /= sum;
        }
    }
    var result: [4][H]f32 = undefined;
    for (&result, 0..) |*lane, k| for (lane, 0..) |*dout, i| {
        var skip: f64 = 0;
        for (0..4) |j| skip += c[j][k] * stage.streams[j][i];
        dout.* = roundBF16(@floatCast(skip + p[k] * roundBF16(routed[i] + shared[i])));
    };
    return .{ .streams = result, .pre = pre };
}

const RouteBufs = struct {
    df: Buffer,
    dx: Buffer,
    dl: Buffer,
    ids: Buffer,
    coeff: Buffer,
    exp_g: Buffer,
    exp_u: Buffer,
    exp_mid: Buffer,
    combined: Buffer,
    out: Buffer,
};

fn gateRoute(gp: *Gpu, lw: *const LayerW, xn: *const [H]f32, bufs: *RouteBufs, picks: *[K]u16, coeff: *[K]f32) !void {
    try bufs.dx.upload(0, std.mem.asBytes(xn));
    try bufs.df.upload(0, &.{0});
    var ga: gpu.Args = .{};
    try ga.add(lw.gate.base());
    try ga.add(bufs.dx.base());
    try ga.add(bufs.dl.base());
    try ga.add(@as(u32, 1));
    try gpu.launch(gp.gate_f, .{ .grid = .{ .x = 6 }, .block = .{ .x = 64 } }, gp.s, &ga);
    var ra: gpu.Args = .{};
    try ra.add(bufs.dl.base());
    try ra.add(lw.bias.base());
    try ra.add(lw.bias.base());
    try ra.add(bufs.df.base());
    try ra.add(@as(c_int, 1));
    try ra.add(@as(c_int, K));
    try ra.add(@as(f32, 1.5));
    try ra.add(@as(f32, 1e-20));
    try ra.add(bufs.ids.base());
    try ra.add(bufs.coeff.base());
    try ra.add(@as(c_int, 0));
    try gpu.launch(gp.route_f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, gp.s, &ra);
    try gp.s.synchronize();
    var raw: [K]i32 = undefined;
    try bufs.ids.download(0, std.mem.asBytes(&raw));
    for (picks, raw) |*p, v| p.* = std.math.cast(u16, v) orelse return error.BadExpert;
    try bufs.coeff.download(0, std.mem.asBytes(coeff));
}

fn experts(gp: *Gpu, a: std.mem.Allocator, f: std.Io.File, io: std.Io, lw: *const LayerW, layer: usize, xn: *const [H]f32, picks: [K]u16, bufs: *RouteBufs, cache: *ExpCache, out: *[H]f32) !void {
    var reader = try sparse.Reader.init(f, io, exact_bytes, lw.bank_base, lw.bank_len, @intCast(layer), picks);
    const staging = try a.alloc(u8, sparse.max_projection_bytes);
    defer a.free(staging);
    try bufs.dx.upload(0, std.mem.asBytes(xn));
    for (picks, 0..) |expert, k| {
        for ([_]vq.Projection{ .gate, .up, .down }, 0..) |proj, pi| {
            const payload = try reader.readProjection(k, proj, staging);
            const key = (@as(u64, layer) << 32) | (@as(u64, expert) << 2) | pi;
            const b = try cache.get(a, gp, key, payload);
            var pa: gpu.Args = .{};
            if (proj == .gate) {
                try pa.add(b.base());
                try pa.add(@as(u32, MID));
                try pa.add(@as(u32, H));
                try pa.add(bufs.dx.base());
                try pa.add(bufs.exp_g.base());
                try gpu.launch(gp.proj, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
            } else if (proj == .up) {
                try pa.add(b.base());
                try pa.add(@as(u32, MID));
                try pa.add(@as(u32, H));
                try pa.add(bufs.dx.base());
                try pa.add(bufs.exp_u.base());
                try gpu.launch(gp.proj, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
                var aa: gpu.Args = .{};
                try aa.add(bufs.exp_g.base());
                try aa.add(bufs.exp_u.base());
                try aa.add(bufs.exp_mid.base());
                try aa.add(@as(u32, MID));
                try gpu.launch(gp.act, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &aa);
            } else {
                try pa.add(b.base());
                try pa.add(@as(u32, H));
                try pa.add(@as(u32, MID));
                try pa.add(bufs.exp_mid.base());
                try pa.add(try bufs.combined.address(k * H * 4));
                try gpu.launch(gp.proj, .{ .grid = .{ .x = H / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
            }
        }
    }
    try gp.s.synchronize();
    var ra: gpu.Args = .{};
    try ra.add(bufs.combined.base());
    try ra.add(bufs.coeff.base());
    try ra.add(bufs.out.base());
    try gpu.launch(gp.reduce, .{ .grid = .{ .x = H / 64 }, .block = .{ .x = 64 } }, gp.s, &ra);
    try gp.s.synchronize();
    try bufs.out.download(0, std.mem.asBytes(out));
}

var g_expcache: ExpCache = .{ .limit = 40 << 30 };

fn forwardToken(a: std.mem.Allocator, gp: *Gpu, f: std.Io.File, io: std.Io, d: *const g.Document, c: *const Cfg, lws: []const LayerW, state: *State, hist: *[2]en.History, pos: usize, token: u32, bufs: *RouteBufs, head: Buffer, head_norm: []const u8, emb_base: u64) !u32 {
    var prior_streams: [4][H]f32 = undefined;
    var prior_pre: [4]f64 = @splat(0.0);
    {
        const lw = &lws[0];
        var embrow: [H]f32 = undefined;
        try emb(f, io, emb_base, token, &embrow);
        var layer_input: [4][H]f32 = undefined;
        for (0..4) |k| layer_input[k] = embrow;
        var row = embrow;
        try norm(&row, lw.an, 1e-20);
        var q: [Q]f32 = undefined;
        var kvr: Row = undefined;
        try project(gp, lw.qa, &row, &q);
        try project(gp, lw.kv, &row, &kvr);
        try norm(&q, lw.qn, 1e-20);
        try norm(&kvr, lw.kn, 1e-20);
        var queries: [64 * KV]f32 = undefined;
        try launchQ4(gp, lw.qb, &q, &queries);
        for (&queries) |*v| v.* = roundBF16(v.*);
        var context: [64 * KV]f32 = undefined;
        try attn(gp, state, c, 0, pos, &queries, &kvr, lw.sinks, &.{}, &context);
        var out: [H]f32 = undefined;
        try oaOb(gp, lw, &context, &out);
        const stage = try attnMerge(0, &out, &layer_input, lw, 1e-20);
        var zero: [H]f32 = @splat(0);
        const bo = try finishBlock(lw, gp, &stage, &zero);
        prior_streams = bo.streams;
        prior_pre = bo.pre;
    }
    var layer: usize = 1;
    while (layer < 40) : (layer += 1) {
        const lw = &lws[layer];
        if (c.isEngram(@intCast(layer))) try en.apply(f, io, a, d, layer, &prior_streams, &hist[if (layer == 1) 0 else 1], token);
        var row: [H]f32 = undefined;
        for (&row, 0..) |*v, j| {
            var s: f64 = 0;
            for (0..4) |i| s += prior_pre[i] * prior_streams[i][j];
            v.* = roundBF16(@floatCast(s));
        }
        try norm(&row, lw.an, 1e-20);
        var q: [Q]f32 = undefined;
        var kvr: Row = undefined;
        try project(gp, lw.qa, &row, &q);
        try project(gp, lw.kv, &row, &kvr);
        try norm(&q, lw.qn, 1e-20);
        try norm(&kvr, lw.kn, 1e-20);
        const ratio = c.compressRatio(@intCast(layer));
        var comp_slice: [MAXPOS]Row = undefined;
        var comp_len: usize = 0;
        if (ratio != 0) {
            const src = c.kvSource(@intCast(layer)) orelse return error.MissingCompressedPool;
            const slot = try sourceSlot(src);
            if (src == layer) try compressor(f, io, a, lw, c, &row, 1e-20, state, slot, pos, ratio);
            const visible = (pos + 1) / ratio;
            if (visible > c.index_topk or visible > MAXPOS or state.groups[slot] != visible) return error.CompressedSelectionNotCovered;
            comp_len = visible;
            @memcpy(comp_slice[0..visible], state.compressed[slot][0..visible]);
        }
        var queries: [64 * KV]f32 = undefined;
        try launchQ4(gp, lw.qb, &q, &queries);
        for (&queries) |*v| v.* = roundBF16(v.*);
        var context: [64 * KV]f32 = undefined;
        try attn(gp, state, c, layer, pos, &queries, &kvr, lw.sinks, comp_slice[0..comp_len], &context);
        var out: [H]f32 = undefined;
        try oaOb(gp, lw, &context, &out);
        const stage = try attnMerge(layer, &out, &prior_streams, lw, 1e-20);
        var picks: [K]u16 = undefined;
        var coeff: [K]f32 = undefined;
        try gateRoute(gp, lw, &stage.xn, bufs, &picks, &coeff);
        var routed: [H]f32 = undefined;
        try experts(gp, a, f, io, lw, layer, &stage.xn, picks, bufs, &g_expcache, &routed);
        const bo = try finishBlock(lw, gp, &stage, &routed);
        prior_streams = bo.streams;
        prior_pre = bo.pre;
    }
    var row: [H]f32 = undefined;
    for (&row, 0..) |*v, j| {
        var s: f64 = 0;
        for (0..4) |i| s += prior_pre[i] * prior_streams[i][j];
        v.* = roundBF16(@floatCast(s));
    }
    var nv: f64 = 0;
    for (row) |v| nv += @as(f64, v) * v;
    const inv = 1 / @sqrt(nv / H + 1e-20);
    for (&row, 0..) |*v, j| {
        const w: f32 = @bitCast(std.mem.readInt(u32, head_norm[j * 4 ..][0..4], .little));
        v.* = roundBF16(@floatCast(@as(f64, v.*) * w * inv));
    }
    var logits: [V]f32 = undefined;
    try launchQ4(gp, head, &row, &logits);
    var best: f32 = -std.math.inf(f32);
    var idx: usize = 0;
    for (logits, 0..) |v, j| if (v > best) {
        best = v;
        idx = j;
    };
    return @intCast(idx);
}

fn sourceSlot(l: u32) !usize {
    return switch (l) {
        2 => 0,
        8 => 1,
        14 => 2,
        20 => 3,
        else => error.InvalidCompressorSource,
    };
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 8) return error.UsageArgs;
    const model_path = args[1];
    const seq_co = args[2];
    const dll = args[3];
    const swa_co = args[4];
    const tok_path = args[5];
    const budget = try std.fmt.parseUnsigned(usize, args[6], 10);
    _ = args[7];

    const t0 = nowMs();
    var gp = try Gpu.init(a, io, dll, seq_co, swa_co);
    const f = try std.Io.Dir.cwd().openFile(io, model_path, .{});
    defer f.close(io);
    const len = try f.length(io);
    if (len != exact_bytes) return error.UnexpectedCheckpointLength;
    const raw = try a.alloc(u8, 5 << 20);
    defer a.free(raw);
    try readExact(f, io, raw, 0);
    var d = try g.Document.parseDeepseek4Index(a, raw, exact_bytes, .{ .tensors = 1024, .metadata_entries = 256 });
    defer d.deinit();
    const cfg_json = @embedFile("families/deepseek_v41/fixtures/flash1017-config.json");
    const c = try Cfg.parseMetadata(a, cfg_json);

    const lws = try a.alloc(LayerW, 40);
    for (0..40) |l| lws[l] = try loadLayer(a, f, io, &d, &gp, l, &c);
    const headt = try tensor(&d, "output.weight", .q4_k, &.{ H, V }, V * stride);
    const head = try uploadQ4(a, f, io, &gp, d.data_offset + headt.offset, headt.len);
    const hnorm = try tensor(&d, "output_norm.weight", .f32, &.{H}, H * 4);
    const head_norm = try readAlloc(a, f, io, d.data_offset + hnorm.offset, hnorm.len);
    const et = d.getTensor("token_embd.weight") orelse return error.MissingTensor;
    std.debug.print("loaded 40 layers + head in {d} ms\n", .{nowMs() - t0});

    var bufs: RouteBufs = .{
        .df = try Buffer.alloc(&gp.r, 4),
        .dx = try Buffer.alloc(&gp.r, H * 4),
        .dl = try Buffer.alloc(&gp.r, E * 4),
        .ids = try Buffer.alloc(&gp.r, K * 4),
        .coeff = try Buffer.alloc(&gp.r, K * 4),
        .exp_g = try Buffer.alloc(&gp.r, MID * 4),
        .exp_u = try Buffer.alloc(&gp.r, MID * 4),
        .exp_mid = try Buffer.alloc(&gp.r, MID * 4),
        .combined = try Buffer.alloc(&gp.r, K * H * 4),
        .out = try Buffer.alloc(&gp.r, H * 4),
    };

    var tokenizer = try tokmod.loadTokenizer(io, a, tok_path);
    defer tokenizer.deinit();
    var inbuf: [8192]u8 = undefined;
    var stdin = std.Io.File.stdin().readerStreaming(io, &inbuf);
    const prompt = try stdin.interface.allocRemaining(a, .limited(1 << 20));
    defer a.free(prompt);
    const ids1 = try tokenizer.encode(a, prompt);
    defer a.free(ids1);
    if (ids1.len == 0 or ids1[0] != 0 or std.mem.indexOfScalar(u32, ids1, 1) != null) return error.UnexpectedPromptEncoding;
    const count = try std.math.add(usize, ids1.len, budget);
    if (budget == 0 or count > MAXPOS) return error.ContextNotImplemented;
    std.debug.print("PROMPT_TOKEN_COUNT {d}, budget {d}\n", .{ ids1.len, budget });

    var state: State = undefined;
    state.reset();
    var hist: [2]en.History = .{ .{}, .{} };
    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(a);
    var token: u32 = 0;
    var tpre: i64 = 0;
    var tdec: i64 = 0;
    for (0..count) |pos| {
        if (pos < ids1.len) token = ids1[pos];
        const ts = nowMs();
        const next = try forwardToken(a, &gp, f, io, &d, &c, lws, &state, &hist, pos, token, &bufs, head, head_norm, d.data_offset + et.offset);
        const dt = nowMs() - ts;
        if (pos + 1 < ids1.len) {
            tpre += dt;
        } else {
            tdec += dt;
        }
        std.debug.print("pos {d} token {d} -> {d} ({d} ms)\n", .{ pos, token, next, dt });
        if (pos + 1 < ids1.len) continue;
        if (next == 1) break;
        try generated.append(a, next);
        if (generated.items.len == budget) break;
        token = next;
    }
    if (generated.items.len == 0) return error.EmptyGeneration;
    const text = try tokenizer.decode(a, generated.items, true);
    defer a.free(text);
    var ob: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &ob);
    try stdout.interface.writeAll(text);
    try stdout.interface.flush();
    std.debug.print("\nprefill {d} ms, decode {d} ms, {d} tokens\n", .{ tpre, tdec, generated.items.len });
}
