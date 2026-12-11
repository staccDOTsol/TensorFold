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
const engdata = @import("ds41_engram_input");

const enI = 6144;
const enO = 5 * H;
var g_lut: [256]f32 = undefined;
var g_lut_ready = false;
var g_wkv: [40]?[]u8 = @splat(null);
var g_wkv_dev: [40]?Buffer = @splat(null);
var g_eng_rows: ?Buffer = null;
var g_lut_dev: ?Buffer = null;
var g_dense: ?Buffer = null;

fn fp8Lut() *const [256]f32 {
    if (!g_lut_ready) {
        for (0..256) |b| {
            const bb: u8 = @intCast(b);
            const e = (bb >> 3) & 15;
            const m = bb & 7;
            const sign: f32 = if (bb >= 128) -1 else 1;
            g_lut[b] = if (e == 15 and m == 7) 0 else if (e == 0)
                sign * @as(f32, @floatFromInt(m)) / 512
            else
                sign * std.math.ldexp(@as(f32, 1 + @as(f32, @floatFromInt(m)) / 8), @as(i32, e) - 7);
        }
        g_lut_ready = true;
    }
    return &g_lut;
}

fn bf16Of(z: u16) f32 {
    return @bitCast(@as(u32, z) << 16);
}

/// Engram gate with the same arithmetic and rounding as ds41_seq_engram.apply, but the
/// fp8 values come from a 256-entry LUT and the layer's WKV tensor is read once per process.
fn engramFast(a: std.mem.Allocator, gp: *Gpu, f: std.Io.File, io: std.Io, d: *const g.Document, layer: usize, streams: *[4][H]f32, hist: *en.History, token: u32) !void {
    g_prof[9] += 1;
    var t0 = nowMs();
    const rows = try engdata.readToken(.{
        .parts = "C:\\models\\ds41\\deepseek-engram\\model-00047-of-00048.safetensors.parts",
        .receipt = "C:\\models\\ds41\\deepseek-engram\\model-00047-of-00048.segments-verified.json",
        .map = "C:\\tf-rocm\\wake\\ds41-token-map-1017\\engram-token-map.bin",
    }, io, a, layer, hist, token);
    var name: [80]u8 = undefined;
    const w = try tensor(d, try std.fmt.bufPrint(&name, "blk.{d}.engram_wkv.weight", .{layer}), .fp8_byte, &.{ enI, enO }, (enI * enO) + (enI / 32) * (enO / 32));
    if (g_wkv[layer] == null) {
        const buf = try a.alloc(u8, w.len);
        try readExact(f, io, buf, d.data_offset + w.offset);
        g_wkv[layer] = buf;
    }
    g_prof[6] += nowMs() - t0;
    t0 = nowMs();
    if (g_wkv_dev[layer] == null) {
        const buf = try a.alloc(u8, w.len);
        defer a.free(buf);
        try readExact(f, io, buf, d.data_offset + w.offset);
        g_wkv_dev[layer] = try Buffer.fromHost(&gp.r, buf);
    }
    const dense = try a.alloc(f32, enO);
    defer a.free(dense);
    try g_eng_rows.?.upload(0, std.mem.sliceAsBytes(&rows));
    try g_lut_dev.?.upload(0, std.mem.sliceAsBytes(fp8Lut()));
    var ea: gpu.Args = .{};
    try ea.add(g_wkv_dev[layer].?.base());
    try ea.add(g_eng_rows.?.base());
    try ea.add(g_lut_dev.?.base());
    try ea.add(g_dense.?.base());
    try ea.add(@as(c_int, enI));
    try ea.add(@as(c_int, enO));
    if (g_engfast != 0) {
        const fe: Function = .{ .r = gp.rms.r, .handle = @ptrFromInt(g_engfast) };
        try gpu.launch(fe, .{ .grid = .{ .x = @intCast((enO + 63) / 64) }, .block = .{ .x = 256 } }, gp.s, &ea);
    } else {
        try gpu.launch(gp.eng_proj, .{ .grid = .{ .x = @intCast((enO + 255) / 256) }, .block = .{ .x = 256 } }, gp.s, &ea);
    }
    try gp.s.synchronize();
    try g_dense.?.download(0, std.mem.sliceAsBytes(dense));
    g_prof[7] += nowMs() - t0;
    t0 = nowMs();
    for (streams, 0..) |*lane, c| {
        const key = dense[c * H ..][0..H];
        var hh: f64 = 0;
        var kk: f64 = 0;
        var hk: f64 = 0;
        for (lane, key) |u, v| {
            hh += @as(f64, u) * u;
            kk += @as(f64, v) * v;
            hk += @as(f64, u) * v;
        }
        const dot = hk / @sqrt((hh / H + 1e-20) * (kk / H + 1e-20) * H);
        const mag = @sqrt(@max(@abs(dot), 1e-6));
        const gate = 1 / (1 + @exp(if (dot >= 0) -mag else mag));
        for (lane, dense[4 * H ..]) |*u, v| {
            const z = roundBF16(@floatCast(@as(f64, u.*) + gate * v));
            u.* = z;
        }
    }
    g_prof[8] += nowMs() - t0;
}
const hip = @import("hip/runtime.zig");
const Context = @import("hip/context.zig").Context;
const Module = @import("hip/module.zig").Module;
const Function = @import("hip/module.zig").Function;
const Stream = @import("hip/stream.zig").Stream;
const Buffer = @import("hip/memory.zig").DeviceBuffer;
const HostBuffer = @import("hip/memory.zig").HostBuffer;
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
    an: []u8,
    qn_dev: Buffer,
    kn_dev: Buffer,
    fnr: []u8,
    sinks: []u8,
    hc_a: []u8,
    hc_ar: []f32,
    bias_host: []f32,
    hc_as: []u8,
    hc_ab: []u8,
    hc_f: []u8,
    hc_fr: []f32,
    hc_fs: []u8,
    hc_fb: []u8,
    bank_base: u64,
    bank_len: usize,
    bank: ?Buffer,
    bank_hdr: [sparse.header_bytes]u8,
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
    if (t.kind != kind or t.rank != shape.len or t.len != size or !std.mem.eql(u64, t.shape[0..t.rank], shape)) {
        std.debug.print("geom {s}: kind {s}/{s} rank {d}/{d} len {d}/{d}\n", .{ key, @tagName(t.kind), @tagName(kind), t.rank, shape.len, t.len, size });
        return error.BadTensorGeometry;
    }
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
    eng_proj: Function,
    rms: Function,
    /// The fused routed-expert gather as a raw handle (8 bytes keeps the by-value Gpu return
    /// small), null when the serve-kernels .co predates it.
    expert6: usize, // 0 = absent
    /// Device-side bf16 rounding (tf_ds41_round_bf16). 0 = absent, host falls back to rounding.
    round_f: usize, // 0 = absent

    fn init(alloc: std.mem.Allocator, io: std.Io, dll: []const u8, seq_co: []const u8, swa_co: []const u8, q4_co: []const u8, kern_co: []const u8) !Gpu {
        var r = try hip.Runtime.openPath(dll);
        errdefer r.close();
        std.debug.print("hl: runtime open\n", .{});
        var ctx = try Context.init(&r, 0);
        std.debug.print("hl: context\n", .{});
        var name: [256]u8 = undefined;
        std.debug.print("GPU: {s}\n", .{try ctx.name(&name)});
        const s = Stream.init(&r) catch |e| {
            std.debug.print("hl: stream failed {s}\n", .{@errorName(e)});
            return e;
        };
        const seq = try std.Io.Dir.cwd().readFileAlloc(io, seq_co, alloc, .limited(64 << 20));
        defer alloc.free(seq);
        const swac = try std.Io.Dir.cwd().readFileAlloc(io, swa_co, alloc, .limited(16 << 20));
        defer alloc.free(swac);
        const mod = Module.load(&r, seq) catch |e| {
            std.debug.print("hl: seq module load failed {s}\n", .{@errorName(e)});
            return e;
        };
        std.debug.print("hl: seq module ok\n", .{});
        const smod = Module.load(&r, swac) catch |e| {
            std.debug.print("hl: swa module load failed {s}\n", .{@errorName(e)});
            return e;
        };
        std.debug.print("hl: swa module ok\n", .{});
        const q4c = try std.Io.Dir.cwd().readFileAlloc(io, q4_co, alloc, .limited(16 << 20));
        defer alloc.free(q4c);
        const q4mod = try Module.load(&r, q4c);
        std.debug.print("hl: q4 module ok\n", .{});
        const kernc = try std.Io.Dir.cwd().readFileAlloc(io, kern_co, alloc, .limited(16 << 20));
        defer alloc.free(kernc);
        const kern = try Module.load(&r, kernc);
        std.debug.print("hl: serve kernels ok\n", .{});
        // Optional: a serve-kernels .co built before the fused expert kernel keeps the 18-launch path.
        const expert6: usize = blk: {
            const f = kern.function("tf_ds41_expert_gather6") catch break :blk 0;
            break :blk @intFromPtr(f.handle.?);
        };
        if (expert6 == 0) std.debug.print("hl: serve kernels without tf_ds41_expert_gather6\n", .{});
        const round_f: usize = blk: {
            const f = kern.function("tf_ds41_round_bf16") catch break :blk 0;
            break :blk @intFromPtr(f.handle.?);
        };
        if (round_f == 0) std.debug.print("hl: serve kernels without tf_ds41_round_bf16\n", .{});
        g_vqfast = blk: {
            const fv = kern.function("tf_ds41_vq_project_fast") catch break :blk 0;
            break :blk @intFromPtr(fv.handle.?);
        };
        g_engfast = blk: {
            const fe = kern.function("tf_ds41_engram_project_fast") catch break :blk 0;
            break :blk @intFromPtr(fe.handle.?);
        };
        return .{
            .r = r,
            .ctx = ctx,
            .s = s,
            .gate_f = try mod.function("tf_dsv41_backbone_gate_bf16"),
            .route_f = try mod.function("tf_dsv41_route_select_backbone"),
            .proj = try mod.function("tf_dsv41_vq_v2_project"),
            .act = try mod.function("tf_dsv41_vq_v2_swiglu"),
            .reduce = try mod.function("tf_dsv41_vq_v2_reduce6"),
            .q4 = try q4mod.function("tf_ds41_q4k_wave"),
            .swa = try smod.function("tf_dsv41_swa_dense_f32"),
            .eng_proj = try kern.function("tf_ds41_engram_project"),
            .rms = try kern.function("tf_ds41_rms_norm_f32"),
            .expert6 = expert6,
            .round_f = round_f,
        };
    }
};

const Scratch = struct {
    dx: Buffer,
    dy: Buffer,
    dq: Buffer,
    ds: Buffer,
    dr: Buffer,
    dc: Buffer,
    dst: Buffer,
    drow: Buffer,
    dnq: Buffer,
    dkv: Buffer,
    dctx: Buffer,
    dmid: Buffer,
    dring: [40]Buffer,
    hq: HostBuffer,
    hctx: HostBuffer,
    hsmall: HostBuffer,
};
var g_scr: ?Scratch = null;
var g_prof: [10]i64 = @splat(0); // engram, attn, route, experts, finish, head
var g_vqfast: usize = 0;
// attn rounded the product on the device and left it there for oaOb.
var g_ctxdev: bool = false;
var g_engfast: usize = 0;

fn launchQ4At(gp: *Gpu, waddr: u64, x: []const f32, y: []f32) !void {
    const s = &g_scr.?;
    try s.dx.upload(0, std.mem.sliceAsBytes(x));
    var args: gpu.Args = .{};
    try args.add(waddr);
    try args.add(s.dx.base());
    try args.add(s.dy.base());
    try args.add(@as(u32, @intCast(x.len)));
    try args.add(@as(u32, @intCast(y.len)));
    try gpu.launch(gp.q4, .{ .grid = .{ .x = @intCast((y.len + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &args);
    try gp.s.synchronize();
    try s.dy.download(0, std.mem.sliceAsBytes(y));
}
fn launchQ4(gp: *Gpu, w: Buffer, x: []const f32, y: []f32) !void {
    try launchQ4At(gp, w.base(), x, y);
}

/// Enqueues one q4 matvec that reads its `k` inputs at `xdev` and writes `n` outputs at `ydev`:
/// nothing is uploaded or downloaded and the stream is left running for the caller to synchronize.
fn enqueueQ4Dev(gp: *Gpu, waddr: u64, xdev: u64, k: usize, ydev: u64, n: usize) !void {
    var args: gpu.Args = .{};
    try args.add(waddr);
    try args.add(xdev);
    try args.add(ydev);
    try args.add(@as(u32, @intCast(k)));
    try args.add(@as(u32, @intCast(n)));
    try gpu.launch(gp.q4, .{ .grid = .{ .x = @intCast((n + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &args);
}

/// launchQ4At with its input already on the device: the upload is skipped, only the product comes back.
fn launchQ4Dev(gp: *Gpu, waddr: u64, xdev: u64, k: usize, y: []f32) !void {
    try enqueueQ4Dev(gp, waddr, xdev, k, g_scr.?.dy.base(), y.len);
    try gp.s.synchronize();
    try g_scr.?.dy.download(0, std.mem.sliceAsBytes(y));
}

/// RMS norm of one row of `n` floats at `xdev`, as norm() computes it: the kernel sums squares in f64
/// in one block and bf16-rounds each output. `out` may be the same address as `xdev` (the kernel reads
/// the whole row before it writes). `shared` is the block's double scratch, which the kernel takes as
/// dynamic shared memory.
/// Round a device float buffer to bf16 in place (matches the host roundBF16 exactly).
fn launchRound(gp: *Gpu, p: u64, n: usize) !void {
    // Reuse the runtime pointer the other kernels carry: Gpu is returned by value, so &gp.r is a
    // different address than stream.r and launch() rejects the mismatch with error.Invalid.
    const f: Function = .{ .r = gp.rms.r, .handle = @ptrFromInt(gp.round_f) };
    var args: gpu.Args = .{};
    try args.add(p);
    try args.add(@as(c_int, @intCast(n)));
    try gpu.launch(f, .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, gp.s, &args);
}

fn launchRms(gp: *Gpu, xdev: u64, w: Buffer, out: u64, n: usize, eps: f32) !void {
    const block: u32 = 256;
    var args: gpu.Args = .{};
    try args.add(xdev);
    try args.add(w.base());
    try args.add(out);
    try args.add(@as(c_int, @intCast(n)));
    try args.add(eps);
    try gpu.launch(gp.rms, .{ .grid = .{ .x = 1 }, .block = .{ .x = block }, .shared = block * @sizeOf(f64) }, gp.s, &args);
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
    const gatet = try tensor(d, try layerNames(&key, l, "ffn_gate_inp.weight"), .bf16, &.{ H, E }, E * H * 2);
    const bank = d.getTensor(try layerNames(&key, l, "ffn_exps_vq.blob")) orelse return error.MissingTensor;
    if (bank.kind != .vq_blob) return error.BadTensorGeometry;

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

    // The two q/kv norm weights are only used by the GPU norms, so they live on the device alone.
    const qn_bytes = try readAlloc(a, f, io, b + qn.offset, qn.len);
    defer a.free(qn_bytes);
    const kn_bytes = try readAlloc(a, f, io, b + kn.offset, kn.len);
    defer a.free(kn_bytes);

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
        .an = try readAlloc(a, f, io, b + an.offset, an.len),
        .qn_dev = try Buffer.fromHost(&gp.r, qn_bytes),
        .kn_dev = try Buffer.fromHost(&gp.r, kn_bytes),
        .fnr = try readAlloc(a, f, io, b + fnr.offset, fnr.len),
        .sinks = try readAlloc(a, f, io, b + sinkt.offset, sinkt.len),
        .hc_a = try readAlloc(a, f, io, b + hca.offset, hca.len),
        .hc_as = try readAlloc(a, f, io, b + hcas.offset, hcas.len),
        .hc_ab = try readAlloc(a, f, io, b + hcab.offset, hcab.len),
        .hc_f = try readAlloc(a, f, io, b + hcf.offset, hcf.len),
        .hc_ar = blk: {
            const raw = try readAlloc(a, f, io, b + hca.offset, hca.len);
            defer a.free(raw);
            const out = try a.alloc(f32, 24 * 4 * H);
            for (0..24 * 4 * H) |i| out[i] = roundBF16(scalar(raw, i));
            break :blk out;
        },
        .hc_fr = blk: {
            const raw = try readAlloc(a, f, io, b + hcf.offset, hcf.len);
            defer a.free(raw);
            const out = try a.alloc(f32, 24 * 4 * H);
            for (0..24 * 4 * H) |i| out[i] = roundBF16(scalar(raw, i));
            break :blk out;
        },
        .bias_host = blk: {
            const biast = try tensor(d, try layerNames(&key, l, "exp_probs_b.bias"), .f32, &.{E}, E * 4);
            const raw = try readAlloc(a, f, io, b + biast.offset, biast.len);
            defer a.free(raw);
            const out = try a.alloc(f32, E);
            for (0..E) |i| out[i] = scalar(raw, i);
            break :blk out;
        },
        .hc_fs = try readAlloc(a, f, io, b + hcfs.offset, hcfs.len),
        .hc_fb = try readAlloc(a, f, io, b + hcfb.offset, hcfb.len),
        .bank_base = b + bank.offset,
        .bank_len = bank.len,
        .bank = undefined,
        .bank_hdr = undefined,
    };
    if (l < stream_from) {
        try readExact(f, io, &lw.bank_hdr, b + bank.offset);
        const buf = try Buffer.alloc(&gp.r, bank.len);
        lw.bank = buf;
        const chunk = try a.alloc(u8, 64 << 20);
        defer a.free(chunk);
        var off: usize = 0;
        while (off < bank.len) {
            const n = @min(chunk.len, bank.len - off);
            try readExact(f, io, chunk[0..n], b + bank.offset + off);
            try buf.upload(off, chunk[0..n]);
            off += n;
        }
    }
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
    const s = &g_scr.?;
    @memcpy(s.hq.bytes[0 .. queries.len * 4], std.mem.sliceAsBytes(queries));
    try s.dq.upload(0, s.hq.bytes[0 .. queries.len * 4]);
    // Every small upload below is sourced from the pinned staging buffer: pageable copies bounce
    // through a driver staging allocation at ~100 MB/s, which was the rest of attention's cost.
    @memcpy(s.hsmall.bytes[0 .. 512 * 4], std.mem.asBytes(&cache[pos % swao.ring_rows]));
    try s.dring[l].upload((pos % swao.ring_rows) * 512 * 4, s.hsmall.bytes[0 .. 512 * 4]);
    @memcpy(s.hsmall.bytes[2048..2304], sinks[0..256]);
    try s.ds.upload(0, s.hsmall.bytes[2048..2304]);
    @memcpy(s.hsmall.bytes[4096 .. 4096 + @sizeOf(Rot)], std.mem.asBytes(&rot));
    try s.dr.upload(0, s.hsmall.bytes[4096 .. 4096 + @sizeOf(Rot)]);
    if (comp.len > 0) {
        const cb = comp.len * 512 * 4;
        @memcpy(s.hsmall.bytes[8192 .. 8192 + cb], std.mem.sliceAsBytes(comp));
        try s.dc.upload(0, s.hsmall.bytes[8192 .. 8192 + cb]);
    }
    var args: gpu.Args = .{};
    try args.add(s.dq.base());
    try args.add(s.dring[l].base());
    try args.add(s.ds.base());
    try args.add(s.dr.base());
    try args.add(@as(c_int, @intCast(pos)));
    try args.add(s.dst.base());
    try args.add(s.dc.base());
    try args.add(@as(c_int, @intCast(comp.len)));
    try gpu.launch(gp.swa, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, gp.s, &args);
    if (gp.round_f != 0) {
        // Round where it lives and leave it on the device for oaOb. The 128 KB download plus the
        // 128 KB upload oaOb then did was the bulk of attention's cost on this box.
        try launchRound(gp, s.dst.base(), 64 * KV);
        g_ctxdev = true;
    } else {
        try gp.s.synchronize();
        try s.dst.download(0, s.hctx.bytes[0 .. context.len * 4]);
        @memcpy(std.mem.sliceAsBytes(context), s.hctx.bytes[0 .. context.len * 4]);
        for (context) |*v| v.* = roundBF16(v.*);
        g_ctxdev = false;
    }
}

fn project(gp: *Gpu, w: Buffer, x: *const [H]f32, out: []f32) !void {
    try launchQ4(gp, w, x, out);
    for (out) |*v| v.* = roundBF16(v.*);
}
fn oaOb(gp: *Gpu, lw: *const LayerW, context: *const [64 * KV]f32, out: *[H]f32) !void {
    // Eight oa projections enqueued back to back on the device, one context upload and one sync
    // (was eight upload+launch+sync+download round trips per layer).
    const s = &g_scr.?;
    var midv: [8192]f32 = undefined;
    if (!g_ctxdev) try s.dctx.upload(0, std.mem.asBytes(context));
    const cbase = if (g_ctxdev) s.dst.base() else s.dctx.base();
    for (0..8) |i| {
        try enqueueQ4Dev(gp, try lw.oa.address(i * oaGroupBytes), cbase + i * 4096 * 4, 4096, s.dmid.base() + i * 1024 * 4, 1024);
    }
    if (gp.round_f != 0) {
        // Round mid on the device: one launch instead of sync + 32 KB down + 32 KB up.
        try launchRound(gp, s.dmid.base(), 8192);
    } else {
        try gp.s.synchronize();
        try s.dmid.download(0, std.mem.asBytes(&midv));
        for (&midv) |*v| v.* = roundBF16(v.*);
        try s.dmid.upload(0, std.mem.asBytes(&midv));
    }
    try enqueueQ4Dev(gp, lw.ob.base(), s.dmid.base(), 8192, s.dy.base(), H);
    try gp.s.synchronize();
    try s.dy.download(0, std.mem.asBytes(out));
    for (out) |*v| v.* = roundBF16(v.*);
}

const Qkv = struct { queries: [64 * KV]f32, kv: Row };

/// Attention's q and kv for one layer. The layer row is uploaded once and qa and kv both read it
/// there; their products stay on the device, gp.rms normalises them in place, and qb takes the normed
/// q as a device pointer, so q never makes the second trip the CPU path made.
/// The oracle bf16-rounds a projection's product before its norm (project()), so the raw q and kv
/// come home once for that rounding and go straight back; two synchronizes remain, one each side.
fn qkv(gp: *Gpu, lw: *const LayerW, row: *const [H]f32) !Qkv {
    const s = &g_scr.?;
    var raw_q: [Q]f32 = undefined;
    var out: Qkv = undefined;
    try s.drow.upload(0, std.mem.asBytes(row));
    try enqueueQ4Dev(gp, lw.qa.base(), s.drow.base(), H, s.dnq.base(), Q);
    try enqueueQ4Dev(gp, lw.kv.base(), s.drow.base(), H, s.dkv.base(), KV);
    if (gp.round_f != 0) {
        // q and kv are rounded where they live; kv comes home once after its norm below.
        try launchRound(gp, s.dnq.base(), Q);
        try launchRound(gp, s.dkv.base(), KV);
    } else {
        try gp.s.synchronize();
        try s.dnq.download(0, std.mem.asBytes(&raw_q));
        try s.dkv.download(0, std.mem.asBytes(&out.kv));
        for (&raw_q) |*v| v.* = roundBF16(v.*);
        for (&out.kv) |*v| v.* = roundBF16(v.*);
        try s.dnq.upload(0, std.mem.asBytes(&raw_q));
        try s.dkv.upload(0, std.mem.asBytes(&out.kv));
    }
    try launchRms(gp, s.dnq.base(), lw.qn_dev, s.dnq.base(), Q, 1e-20);
    try launchRms(gp, s.dkv.base(), lw.kn_dev, s.dkv.base(), KV, 1e-20);
    try launchQ4Dev(gp, lw.qb.base(), s.dnq.base(), Q, &out.queries);
    try s.dkv.download(0, std.mem.asBytes(&out.kv));
    for (&out.queries) |*v| v.* = roundBF16(v.*);
    return out;
}

fn makeMix(comptime T: type, residual: *const [4][H]f32, w: []const f32, scale: []const u8, bias: []const u8, eps: f32, stable: bool) !struct { pre: [4]T, post: [4]T, c: [4][4]T } {
    var m: [24]T = undefined;
    var ss: T = 0;
    if (stable and T == f32) {
        // 8-wide: the old 32-bucket scatter (parts[i % 32]) is serialising and blocks vectorisation.
        const Vf = @Vector(8, f32);
        var ss8: Vf = @splat(0);
        for (residual) |row| {
            var i: usize = 0;
            while (i + 8 <= H) : (i += 8) {
                const v: Vf = row[i..][0..8].*;
                ss8 += v * v;
            }
        }
        ss = @reduce(.Add, ss8);
    } else {
        for (residual) |rr| {
            for (rr) |x| ss += @as(T, x) * x;
        }
    }
    const inv: T = 1 / @sqrt(ss / @as(T, 4 * H) + @as(T, eps));
    for (&m, 0..) |*v, j| {
        var dot: T = 0;
        if (stable and T == f32) {
            // Same 24 x 20480 dots, 8 lanes at a time against the flattened residual.
            const Vf = @Vector(8, f32);
            var d8: Vf = @splat(0);
            const wj = w[j * 4 * H ..][0 .. 4 * H];
            var k: usize = 0;
            while (k < 4 * H) : (k += 8) {
                const wv: Vf = wj[k..][0..8].*;
                var rv: Vf = undefined;
                inline for (0..8) |e| {
                    const idx = k + e;
                    rv[e] = residual[idx / H][idx % H];
                }
                d8 += wv * rv;
            }
            dot = @reduce(.Add, d8);
        } else {
            for (0..4 * H) |i| dot = @mulAdd(T, @as(T, w[j * 4 * H + i]), @as(T, residual[i / H][i % H]), dot);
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
    const m = try makeMix(f32, residual, lw.hc_ar, lw.hc_as, lw.hc_ab, eps, l >= 2);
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
    var flat64: [4 * H]f64 = undefined;
    for (flat[0 .. 4 * H], 0..) |x, i| flat64[i] = x;
    var ss: f64 = 0;
    for (flat64) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / (4 * H) + 1e-20);
    var h: [24]f64 = undefined;
    {
        // 24 x 20480 f64 dots, 4 lanes at a time; reordered sums are safe because the result is bf16-rounded.
        const Vd = @Vector(4, f64);
        for (&h, 0..) |*v, k| {
            var acc: Vd = @splat(0);
            const wk = lw.hc_fr[k * 4 * H ..][0 .. 4 * H];
            var j: usize = 0;
            while (j + 4 <= 4 * H) : (j += 4) {
                const a: Vd = flat64[j..][0..4].*;
                const b: Vd = @floatCast(@as(@Vector(4, f32), wk[j..][0..4].*));
                acc += a * b;
            }
            v.* = @reduce(.Add, acc) * inv;
        }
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
    /// The fused kernel's 18 payload addresses (expert-major gate/up/down), rewritten per layer.
    wa: Buffer,
};

fn routeScore(z: f32) f64 {
    const zd: f64 = z;
    const e = @exp(@min(zd, 20));
    return @sqrt(if (zd > 20) zd else if (zd < -10) e - 0.5 * e * e else @log(1 + e));
}

fn lwbias(gp: *Gpu, lw: *const LayerW, out: *[E]f32) !void {
    _ = gp;
    try lw.bias.download(0, std.mem.asBytes(out));
}

fn gateRoute(gp: *Gpu, lw: *const LayerW, xn: *const [H]f32, bufs: *RouteBufs, picks: *[K]u16, coeff: *[K]f32) !void {
    try bufs.dx.upload(0, std.mem.asBytes(xn));
    try bufs.df.upload(0, &.{0});
    var ga: gpu.Args = .{};
    try ga.add(lw.gate.base());
    try ga.add(bufs.dx.base());
    try ga.add(bufs.dl.base());
    try ga.add(@as(u32, 1));
    try gpu.launch(gp.gate_f, .{ .grid = .{ .x = 6 }, .block = .{ .x = 64 } }, gp.s, &ga);
    try gp.s.synchronize();
    // Host-exact selection over the 384 gate logits (the GPU route's ties diverge from the
    // verified oracle; the oracle itself keeps this host correction). 1.5 KB down, 384 f64 ops.
    var z: [E]f32 = undefined;
    try bufs.dl.download(0, std.mem.asBytes(&z));
    var keys: [E]f64 = undefined;
    for (z, lw.bias_host, 0..) |v, bv, i| keys[i] = routeScore(v) + bv;
    var mass: f64 = 0;
    var chosen: [K]u16 = undefined;
    var chosen_key: [K]f64 = undefined;
    for (0..K) |t| {
        var top: usize = 0;
        for (keys, 0..) |v, i| if (v > keys[top]) {
            top = i;
        };
        if (!std.math.isFinite(keys[top])) return error.InvalidRouteScore;
        chosen[t] = @intCast(top);
        chosen_key[t] = keys[top];
        mass += routeScore(z[top]);
        keys[top] = -std.math.inf(f64);
    }
    if (mass <= 0) return error.InvalidRouteScore;
    for (chosen, 0..) |id, t| {
        picks[t] = id;
        coeff[t] = @floatCast(routeScore(z[id]) * 1.5 / (mass + 1e-20));
    }
    // The reduce and the fused gather both read the weights from the device.
    try bufs.coeff.upload(0, std.mem.asBytes(coeff));
}

// One tf_ds41_expert_gather6 launch per layer (gate, up, swiglu, down and the six-way sum) instead of
// 6 experts x [gate, up, swiglu, down] + reduce6 = 19 launches; false restores that path in one line.
const expert_fusion = false;

fn experts(gp: *Gpu, a: std.mem.Allocator, f: std.Io.File, io: std.Io, lw: *const LayerW, layer: usize, xn: *const [H]f32, picks: [K]u16, bufs: *RouteBufs, cache: *ExpCache, out: *[H]f32) !void {
    try bufs.dx.upload(0, std.mem.asBytes(xn));
    const staging = try a.alloc(u8, sparse.max_projection_bytes);
    defer a.free(staging);
    var reader: ?sparse.Reader = null;
    var plan: [6]vq.ExpertRead = undefined;
    if (lw.bank) |bank| {
        plan = try vq.backboneReadPlan(&lw.bank_hdr, lw.bank_len, lw.bank_len, @intCast(layer), picks);
        _ = bank;
    } else {
        reader = try sparse.Reader.init(f, io, exact_bytes, lw.bank_base, lw.bank_len, @intCast(layer), picks);
    }
    // The 18 payload addresses the fused kernel gathers: expert-major, gate then up then down.
    var waddrs: [K * 3]u64 = undefined;
    for (picks, 0..) |expert, k| {
        for ([_]vq.Projection{ .gate, .up, .down }, 0..) |proj, pi| {
            waddrs[k * 3 + pi] = if (lw.bank) |bank|
                try bank.address(plan[k].windows[pi].offset)
            else blk: {
                const payload = try reader.?.readProjection(k, proj, staging);
                const key = (@as(u64, layer) << 32) | (@as(u64, expert) << 2) | pi;
                break :blk (try cache.get(a, gp, key, payload)).base();
            };
        }
    }
    if (expert_fusion and gp.expert6 != 0) {
        try bufs.wa.upload(0, std.mem.asBytes(&waddrs));
        var fa: gpu.Args = .{};
        try fa.add(bufs.dx.base());
        try fa.add(bufs.wa.base());
        try fa.add(bufs.coeff.base());
        try fa.add(bufs.out.base());
        try fa.add(@as(u32, H));
        try fa.add(@as(u32, MID));
        const ef: Function = .{ .r = &gp.r, .handle = @ptrFromInt(gp.expert6) };
        {
            const rc = gp.r.api.hipModuleLaunchKernel(ef.handle, K, 1, 1, 1024, 1, 1, 0, gp.s.handle, fa.pointers(), null);
            std.debug.print("hl: expert launch rc {d} args {d} bytes {d}\n", .{ rc, fa.count, fa.used });
            if (rc != 0) return error.Invalid;
        }
        try gp.s.synchronize();
        try bufs.out.download(0, std.mem.asBytes(out));
        return;
    }
    for (0..K) |k| {
        for ([_]vq.Projection{ .gate, .up, .down }, 0..) |proj, pi| {
            const waddr = waddrs[k * 3 + pi];
            var pa: gpu.Args = .{};
            if (proj == .gate) {
                try pa.add(waddr);
                try pa.add(@as(u32, MID));
                try pa.add(@as(u32, H));
                try pa.add(bufs.dx.base());
                try pa.add(bufs.exp_g.base());
                if (g_vqfast != 0) {
                    const fp: Function = .{ .r = gp.rms.r, .handle = @ptrFromInt(g_vqfast) };
                    try gpu.launch(fp, .{ .grid = .{ .x = @intCast((MID + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &pa);
                } else {
                    try gpu.launch(gp.proj, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
                }
            } else if (proj == .up) {
                try pa.add(waddr);
                try pa.add(@as(u32, MID));
                try pa.add(@as(u32, H));
                try pa.add(bufs.dx.base());
                try pa.add(bufs.exp_u.base());
                if (g_vqfast != 0) {
                    const fp: Function = .{ .r = gp.rms.r, .handle = @ptrFromInt(g_vqfast) };
                    try gpu.launch(fp, .{ .grid = .{ .x = @intCast((MID + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &pa);
                } else {
                    try gpu.launch(gp.proj, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
                }
                var aa: gpu.Args = .{};
                try aa.add(bufs.exp_g.base());
                try aa.add(bufs.exp_u.base());
                try aa.add(bufs.exp_mid.base());
                try aa.add(@as(u32, MID));
                try gpu.launch(gp.act, .{ .grid = .{ .x = MID / 64 }, .block = .{ .x = 64 } }, gp.s, &aa);
            } else {
                try pa.add(waddr);
                try pa.add(@as(u32, H));
                try pa.add(@as(u32, MID));
                try pa.add(bufs.exp_mid.base());
                try pa.add(try bufs.combined.address(k * H * 4));
                if (g_vqfast != 0) {
                    const fp: Function = .{ .r = gp.rms.r, .handle = @ptrFromInt(g_vqfast) };
                    try gpu.launch(fp, .{ .grid = .{ .x = @intCast((H + 7) / 8) }, .block = .{ .x = 256 } }, gp.s, &pa);
                } else {
                    try gpu.launch(gp.proj, .{ .grid = .{ .x = H / 64 }, .block = .{ .x = 64 } }, gp.s, &pa);
                }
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

var g_expcache: ExpCache = .{ .limit = 6 << 30 };
const stream_from: usize = 40;
const skip_engram = false;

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
        var qkv_out = try qkv(gp, lw, &row);
        var context: [64 * KV]f32 = undefined;
        try attn(gp, state, c, 0, pos, &qkv_out.queries, &qkv_out.kv, lw.sinks, &.{}, &context);
        if (pos == 0) std.debug.print("d0: attn ok\n", .{});
        var out: [H]f32 = undefined;
        try oaOb(gp, lw, &context, &out);
        if (pos == 0) std.debug.print("d0: oaOb ok\n", .{});
        const stage = try attnMerge(0, &out, &layer_input, lw, 1e-20);
        if (pos == 0) std.debug.print("d0: merge ok\n", .{});
        var zero: [H]f32 = @splat(0);
        const bo = try finishBlock(lw, gp, &stage, &zero);
        prior_streams = bo.streams;
        prior_pre = bo.pre;
    }
    var layer: usize = 1;
    while (layer < 40) : (layer += 1) {
        const lw = &lws[layer];
        var tp = nowMs();
        if (c.isEngram(@intCast(layer)) and !skip_engram) engramFast(a, gp, f, io, d, layer, &prior_streams, &hist[if (layer == 1) 0 else 1], token) catch |e| {
            std.debug.print("engram layer {d} GPU failed: {s}\n", .{ layer, @errorName(e) });
            try en.apply(f, io, a, d, layer, &prior_streams, &hist[if (layer == 1) 0 else 1], token);
        };
        g_prof[0] += nowMs() - tp;
        tp = nowMs();
        var row: [H]f32 = undefined;
        for (&row, 0..) |*v, j| {
            var s: f64 = 0;
            for (0..4) |i| s += prior_pre[i] * prior_streams[i][j];
            v.* = roundBF16(@floatCast(s));
        }
        try norm(&row, lw.an, 1e-20);
        var qkv_out = try qkv(gp, lw, &row);
        const ratio = c.compressRatio(@intCast(layer));
        const comp_slice = try a.alloc(Row, MAXPOS);
        defer a.free(comp_slice);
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
        var context: [64 * KV]f32 = undefined;
        try attn(gp, state, c, layer, pos, &qkv_out.queries, &qkv_out.kv, lw.sinks, comp_slice[0..comp_len], &context);
        var out: [H]f32 = undefined;
        try oaOb(gp, lw, &context, &out);
        const stage = try attnMerge(layer, &out, &prior_streams, lw, 1e-20);
        g_prof[1] += nowMs() - tp;
        tp = nowMs();
        var picks: [K]u16 = undefined;
        var coeff: [K]f32 = undefined;
        try gateRoute(gp, lw, &stage.xn, bufs, &picks, &coeff);
        g_prof[2] += nowMs() - tp;
        tp = nowMs();
        var routed: [H]f32 = undefined;
        try experts(gp, a, f, io, lw, layer, &stage.xn, picks, bufs, &g_expcache, &routed);
        g_prof[3] += nowMs() - tp;
        tp = nowMs();
        const bo = try finishBlock(lw, gp, &stage, &routed);
        g_prof[4] += nowMs() - tp;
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
    const tp2 = nowMs();
    const logits = try a.alloc(f32, V);
    defer a.free(logits);
    try launchQ4(gp, head, &row, logits);
    g_prof[5] += nowMs() - tp2;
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
    var res: ?anyerror = null;
    const t = try std.Thread.spawn(.{ .stack_size = 256 << 20 }, workerMain, .{ init, &res });
    t.join();
    if (res) |e| return e;
}

fn workerMain(init: std.process.Init, res: *?anyerror) void {
    if (runBody(init)) |_| {} else |e| {
        res.* = e;
    }
}

fn runBody(init: std.process.Init) !void {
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

    const t0 = nowMs();
    var gp = try Gpu.init(a, io, dll, seq_co, swa_co, args[7], "tf-dsv41-serve-kernels-gfx1151.co");
    {
        var scr: Scratch = .{
            .dx = try Buffer.alloc(&gp.r, 8192 * 4),
            .dy = try Buffer.alloc(&gp.r, V * 4),
            .dq = try Buffer.alloc(&gp.r, 64 * KV * 4),
            .ds = try Buffer.alloc(&gp.r, 256),
            .dr = try Buffer.alloc(&gp.r, 256),
            .dc = try Buffer.alloc(&gp.r, MAXPOS * 512 * 4),
            .dst = try Buffer.alloc(&gp.r, 64 * KV * 4),
            .drow = try Buffer.alloc(&gp.r, H * 4),
            .dnq = try Buffer.alloc(&gp.r, Q * 4),
            .dkv = try Buffer.alloc(&gp.r, KV * 4),
            .dctx = try Buffer.alloc(&gp.r, 64 * KV * 4),
            .dmid = try Buffer.alloc(&gp.r, 8192 * 4),
            .dring = undefined,
            .hq = try HostBuffer.alloc(&gp.r, 64 * 512 * 4),
            .hctx = try HostBuffer.alloc(&gp.r, 64 * 512 * 4),
            .hsmall = try HostBuffer.alloc(&gp.r, 2 << 20),
        };
        for (0..40) |l| scr.dring[l] = try Buffer.alloc(&gp.r, swao.ring_rows * 512 * 4);
        g_scr = scr;
        g_eng_rows = try Buffer.alloc(&gp.r, enI * 2);
        g_lut_dev = try Buffer.alloc(&gp.r, 256 * 4);
        g_dense = try Buffer.alloc(&gp.r, enO * 4);
    }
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

    {
        const m = try gp.ctx.memInfo();
        std.debug.print("pool before load: free {d:.1} GB / total {d:.1} GB\n", .{ @as(f64, @floatFromInt(m.free)) / 1e9, @as(f64, @floatFromInt(m.total)) / 1e9 });
    }
    const lws = try a.alloc(LayerW, 40);
    for (0..40) |l| {
        lws[l] = try loadLayer(a, f, io, &d, &gp, l, &c);
        const gpm = gp.ctx.memInfo() catch null;
        if (gpm) |mm| std.debug.print("layer {d} ok: pool free {d:.2} GB\n", .{ l, @as(f64, @floatFromInt(mm.free)) / 1e9 }) else std.debug.print("layer {d} ok\n", .{l});
    }
    {
        const m = try gp.ctx.memInfo();
        std.debug.print("pool after load: free {d:.1} GB / total {d:.1} GB\n", .{ @as(f64, @floatFromInt(m.free)) / 1e9, @as(f64, @floatFromInt(m.total)) / 1e9 });
    }
    const headt = try tensor(&d, "output.weight", .q4_k, &.{ H, V }, V * stride);
    const head = try uploadQ4(a, f, io, &gp, d.data_offset + headt.offset, headt.len);
    const hnorm = try tensor(&d, "output_norm.weight", .f32, &.{H}, H * 4);
    const head_norm = try readAlloc(a, f, io, d.data_offset + hnorm.offset, hnorm.len);
    const et = d.getTensor("token_embd.weight") orelse return error.MissingTensor;
    std.debug.print("loaded 40 layers + head in {d} ms\n", .{nowMs() - t0});

    var waddrs0: [K * 3]u64 = @splat(0);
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
        .wa = try Buffer.fromHost(&gp.r, std.mem.asBytes(&waddrs0)),
    };

    var tokenizer = try tokmod.loadTokenizer(io, a, tok_path);
    defer tokenizer.deinit();
    var inbuf: [1 << 20]u8 = undefined;
    var stdin = std.Io.File.stdin().readerStreaming(io, &inbuf);
    var ob: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &ob);
    _ = budget;
    // Serving loop: one request per line, "<budget> <prompt>" with the prompt's newlines sent
    // as 0x01. Reply = the tokenizer's text, then the END sentinel, flushed per request.
    while (true) {
        var hdr: [4]u8 = undefined;
        stdin.interface.readSliceAll(&hdr) catch |e| switch (e) {
            error.EndOfStream => break,
            else => return e,
        };
        const need = std.mem.readInt(u32, &hdr, .little);
        if (need == 0 or need > (1 << 20)) break;
        const payload = try a.alloc(u8, need);
        defer a.free(payload);
        try stdin.interface.readSliceAll(payload);
        const sp = std.mem.indexOfScalar(u8, payload, ' ') orelse continue;
        const req_budget = std.fmt.parseInt(usize, payload[0..sp], 10) catch continue;
        const prompt = payload[sp + 1 ..];
        for (prompt) |*ch| {
            if (ch.* == 1) ch.* = '\n';
        }
        request: {
            const ids1 = tokenizer.encode(a, prompt) catch break :request;
            defer a.free(ids1);
            if (ids1.len == 0 or ids1[0] != 0 or std.mem.indexOfScalar(u32, ids1, 1) != null) break :request;
            const count = std.math.add(usize, ids1.len, req_budget) catch break :request;
            if (req_budget == 0 or count > MAXPOS) break :request;
            std.debug.print("PROMPT_TOKEN_COUNT {d}, budget {d}\n", .{ ids1.len, req_budget });

            const state = a.create(State) catch break :request;
            defer a.destroy(state);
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
                const next = try forwardToken(a, &gp, f, io, &d, &c, lws, state, &hist, pos, token, &bufs, head, head_norm, d.data_offset + et.offset);
                const dt = nowMs() - ts;
                if (pos + 1 < ids1.len) {
                    tpre += dt;
                } else {
                    tdec += dt;
                }
                std.debug.print("pos {d} token {d} -> {d} ({d} ms) [eng {d} attn {d} route {d} exp {d} fin {d} head {d}] engbreak rt {d} kern {d} gate {d} n {d}\n", .{ pos, token, next, dt, g_prof[0], g_prof[1], g_prof[2], g_prof[3], g_prof[4], g_prof[5], g_prof[6], g_prof[7], g_prof[8], g_prof[9] });
                g_prof = @splat(0);
                if (pos + 1 < ids1.len) continue;
                if (next == 1) break;
                try generated.append(a, next);
                if (generated.items.len == req_budget) break;
                token = next;
            }
            if (generated.items.len == 0) break :request;
            const text = tokenizer.decode(a, generated.items, true) catch break :request;
            defer a.free(text);
            try stdout.interface.writeAll(text);
            std.debug.print("\nprefill {d} ms, decode {d} ms, {d} tokens\n", .{ tpre, tdec, generated.items.len });
        }
        try stdout.interface.writeAll("\x01\x02END\x02\x01\n");
        try stdout.interface.flush();
        std.debug.print("SENT written, awaiting next line\n", .{});
    }
    std.debug.print("stdin closed, exiting\n", .{});
}
