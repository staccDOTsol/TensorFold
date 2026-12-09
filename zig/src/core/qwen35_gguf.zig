//! Dense Qwen3.5 from a GGUF file. One f32 token at a time, matching llama.cpp's Qwen3.5 graph.
const std = @import("std");
const gguf = @import("gguf.zig");
const gemv = @import("gguf_gemv.zig");
const Mat = gemv.Mat;

const Spec = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    vocab: usize,
    heads: usize,
    kv: usize,
    head: usize,
    rope: usize,
    k_heads: usize,
    v_heads: usize,
    width: usize,
    taps: usize,
    conv_dim: usize,
    eps: f32,
    theta: f64,
    every: usize,
};

const Layer = struct {
    norm: []f32,
    post: []f32,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
    linear: bool,
    qkv: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    z: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    alpha: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    beta: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    conv: []f32 = &.{},
    a: []f32 = &.{},
    dt: []f32 = &.{},
    ssm_norm: []f32 = &.{},
    outm: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    q: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    k: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    v: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    o: Mat = .{ .kind = .f32, .bytes = &.{}, .rows = 0, .cols = 0 },
    qn: []f32 = &.{},
    kn: []f32 = &.{},
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    file: gguf.File,
    spec: Spec,
    embed: Mat,
    final: []f32,
    layers: []Layer,
    h: []f32,
    scratch: []f32,
    conv_state: []f32,
    ssm: []f32,
    keys: []f32,
    values: []f32,
    logits: []f32,
    cap: usize,
    pos: u32 = 0,

    pub fn deinit(m: *Model, io: std.Io) void {
        const a = m.gpa;
        a.free(m.final);
        for (m.layers) |l| {
            a.free(l.norm);
            a.free(l.post);
            a.free(l.conv);
            a.free(l.a);
            a.free(l.dt);
            a.free(l.ssm_norm);
            a.free(l.qn);
            a.free(l.kn);
        }
        a.free(m.layers);
        a.free(m.h);
        a.free(m.scratch);
        a.free(m.conv_state);
        a.free(m.ssm);
        a.free(m.keys);
        a.free(m.values);
        a.free(m.logits);
        m.file.close(io);
    }
};

fn field(doc: *const gguf.Document, arch: []const u8, suffix: []const u8) !f64 {
    const v = gguf.views.scoped(doc, arch, suffix) orelse return error.MissingQwen35Field;
    if (v.float()) |n| return n else |_| {}
    if (v.unsigned()) |n| return @floatFromInt(n) else |_| {}
    return error.BadQwen35Field;
}

fn take(doc: *const gguf.Document, comptime fmt: []const u8, args: anytype) !gguf.Tensor {
    var buf: [80]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.MissingQwen35Tensor;
    return doc.getTensor(name) orelse error.MissingQwen35Tensor;
}

fn asMat(t: gguf.Tensor) Mat {
    const cols: usize = @intCast(t.shape[0]);
    const rows: usize = if (t.rank < 2) 1 else @intCast(t.shape[1]);
    return .{ .kind = t.kind, .bytes = t.bytes, .rows = rows, .cols = if (t.rank < 2) cols else cols };
}

fn loadFlat(a: std.mem.Allocator, t: gguf.Tensor) ![]f32 {
    const m = asMat(t);
    const cols: usize = if (t.rank < 2) @intCast(t.shape[0]) else @intCast(t.shape[0]);
    const rows: usize = if (t.rank < 2) 1 else @intCast(t.shape[1]);
    const use = Mat{ .kind = m.kind, .bytes = m.bytes, .rows = rows, .cols = cols };
    const out = try a.alloc(f32, rows * cols);
    for (0..rows) |r| try gemv.readRow(use, r, out[r * cols ..][0..cols]);
    return out;
}

fn rms(x: []const f32, w: []const f32, eps: f32, out: []f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, g| o.* = v * inv * g;
}

fn l2(x: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss + eps);
    for (x) |*v| v.* *= inv;
}

fn silu(v: f32) f32 {
    return v / (1 + @exp(-v));
}
fn softplus(v: f32) f32 {
    return @max(v, 0) + @log(@as(f32, 1) + @exp(-@abs(v)));
}

fn rope(x: []f32, pos: u32, rope_dim: usize, theta: f64) void {
    const half = rope_dim / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, theta, -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rope_dim)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        const cs: f32 = @floatCast(@cos(ang));
        const sn: f32 = @floatCast(@sin(ang));
        const a = x[i];
        const b = x[i + half];
        x[i] = a * cs - b * sn;
        x[i + half] = b * cs + a * sn;
    }
}

pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8, cap: usize) !Model {
    var file = try gguf.File.open(a, io, path, .{});
    errdefer file.close(io);
    const doc = &file.document;
    const arch_v = doc.get("general.architecture") orelse return error.MissingQwen35Field;
    if (arch_v != .string or !std.mem.eql(u8, arch_v.string, "qwen35")) return error.BadQwen35Field;
    const arch = arch_v.string;
    const width: usize = @intFromFloat(try field(doc, arch, "ssm.state_size"));
    const v_heads: usize = @intFromFloat(try field(doc, arch, "ssm.time_step_rank"));
    const k_heads: usize = @intFromFloat(try field(doc, arch, "ssm.group_count"));
    const taps: usize = @intFromFloat(try field(doc, arch, "ssm.conv_kernel"));
    var spec = Spec{
        .hidden = @intFromFloat(try field(doc, arch, "embedding_length")),
        .intermediate = @intFromFloat(try field(doc, arch, "feed_forward_length")),
        .layers = @intFromFloat(try field(doc, arch, "block_count")),
        .vocab = 0,
        .heads = @intFromFloat(try field(doc, arch, "attention.head_count")),
        .kv = @intFromFloat(try field(doc, arch, "attention.head_count_kv")),
        .head = @intFromFloat(try field(doc, arch, "attention.key_length")),
        .rope = @intFromFloat(try field(doc, arch, "rope.dimension_count")),
        .k_heads = k_heads,
        .v_heads = v_heads,
        .width = width,
        .taps = taps,
        .conv_dim = k_heads * width * 2 + v_heads * width,
        .eps = @floatCast(try field(doc, arch, "attention.layer_norm_rms_epsilon")),
        .theta = try field(doc, arch, "rope.freq_base"),
        .every = @intFromFloat(try field(doc, arch, "full_attention_interval")),
    };
    const embed_t = try take(doc, "token_embd.weight", .{});
    spec.vocab = if (embed_t.rank < 2) @intCast(embed_t.shape[0]) else @intCast(embed_t.shape[1]);
    const layers = try a.alloc(Layer, spec.layers);
    errdefer a.free(layers);
    for (layers, 0..) |*layer, i| {
        const linear = (i + 1) % spec.every != 0;
        layer.* = .{
            .norm = try loadFlat(a, try take(doc, "blk.{d}.attn_norm.weight", .{i})),
            .post = try loadFlat(a, try take(doc, "blk.{d}.post_attention_norm.weight", .{i})),
            .ffn_gate = asMat(try take(doc, "blk.{d}.ffn_gate.weight", .{i})),
            .ffn_up = asMat(try take(doc, "blk.{d}.ffn_up.weight", .{i})),
            .ffn_down = asMat(try take(doc, "blk.{d}.ffn_down.weight", .{i})),
            .linear = linear,
        };
        if (linear) {
            layer.qkv = asMat(try take(doc, "blk.{d}.attn_qkv.weight", .{i}));
            layer.z = asMat(try take(doc, "blk.{d}.attn_gate.weight", .{i}));
            layer.alpha = asMat(try take(doc, "blk.{d}.ssm_alpha.weight", .{i}));
            layer.beta = asMat(try take(doc, "blk.{d}.ssm_beta.weight", .{i}));
            layer.conv = try loadFlat(a, try take(doc, "blk.{d}.ssm_conv1d.weight", .{i}));
            layer.a = try loadFlat(a, try take(doc, "blk.{d}.ssm_a", .{i}));
            layer.dt = try loadFlat(a, try take(doc, "blk.{d}.ssm_dt.bias", .{i}));
            layer.ssm_norm = try loadFlat(a, try take(doc, "blk.{d}.ssm_norm.weight", .{i}));
            layer.outm = asMat(try take(doc, "blk.{d}.ssm_out.weight", .{i}));
        } else {
            layer.q = asMat(try take(doc, "blk.{d}.attn_q.weight", .{i}));
            layer.k = asMat(try take(doc, "blk.{d}.attn_k.weight", .{i}));
            layer.v = asMat(try take(doc, "blk.{d}.attn_v.weight", .{i}));
            layer.o = asMat(try take(doc, "blk.{d}.attn_output.weight", .{i}));
            layer.qn = try loadFlat(a, try take(doc, "blk.{d}.attn_q_norm.weight", .{i}));
            layer.kn = try loadFlat(a, try take(doc, "blk.{d}.attn_k_norm.weight", .{i}));
        }
    }
    const big = @max(spec.conv_dim, spec.intermediate, spec.heads * spec.head * 2);
    return .{
        .gpa = a,
        .file = file,
        .spec = spec,
        .embed = asMat(embed_t),
        .final = try loadFlat(a, try take(doc, "output_norm.weight", .{})),
        .layers = layers,
        .h = try a.alloc(f32, spec.hidden),
        .scratch = try a.alloc(f32, big * 4),
        .conv_state = try a.alloc(f32, spec.layers * spec.conv_dim * (spec.taps - 1)),
        .ssm = try a.alloc(f32, spec.layers * spec.v_heads * spec.width * spec.width),
        .keys = try a.alloc(f32, spec.layers * spec.kv * cap * spec.head),
        .values = try a.alloc(f32, spec.layers * spec.kv * cap * spec.head),
        .logits = try a.alloc(f32, spec.vocab),
        .cap = cap,
    };
}

fn gem(m: Mat, x: []const f32, y: []f32) !void {
    try gemv.gemv(m, x, y);
}

fn delta(s: *Model, layer_i: usize, layer: Layer, x: []const f32, dst: []f32) !void {
    const sp = s.spec;
    const qkv = s.scratch[0..sp.conv_dim];
    const z = s.scratch[sp.conv_dim .. sp.conv_dim + sp.v_heads * sp.width];
    const ab = s.scratch[sp.conv_dim + sp.v_heads * sp.width ..][0 .. sp.v_heads * 2];
    try gem(layer.qkv, x, qkv);
    try gem(layer.z, x, z);
    try gem(layer.alpha, x, ab[0..sp.v_heads]);
    try gem(layer.beta, x, ab[sp.v_heads..][0..sp.v_heads]);
    const state = s.conv_state[layer_i * sp.conv_dim * (sp.taps - 1) ..][0 .. sp.conv_dim * (sp.taps - 1)];
    var mixed: [8192]f32 = undefined;
    if (sp.conv_dim > mixed.len) return error.BadQwen35Field;
    for (0..sp.conv_dim) |c| {
        var acc: f32 = 0;
        for (0..sp.taps) |tap| {
            const sample = if (tap + 1 == sp.taps) qkv[c] else state[tap * sp.conv_dim + c];
            acc += sample * layer.conv[c * sp.taps + tap];
        }
        mixed[c] = silu(acc);
        if (sp.taps > 2) {
            var tap: usize = 0;
            while (tap + 2 < sp.taps) : (tap += 1) state[tap * sp.conv_dim + c] = state[(tap + 1) * sp.conv_dim + c];
        }
        state[(sp.taps - 2) * sp.conv_dim + c] = qkv[c];
    }
    const kd = sp.k_heads * sp.width;
    const q = mixed[0..kd];
    const k = mixed[kd .. kd * 2];
    const v = mixed[kd * 2 .. kd * 2 + sp.v_heads * sp.width];
    for (0..sp.k_heads) |h| l2(q[h * sp.width ..][0..sp.width], sp.eps);
    for (0..sp.k_heads) |h| l2(k[h * sp.width ..][0..sp.width], sp.eps);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(sp.width)));
    var yhead: [8192]f32 = undefined;
    for (0..sp.v_heads) |h| {
        const g = @exp(layer.a[h] * softplus(ab[h] + layer.dt[h]));
        const beta = 1 / (1 + @exp(-ab[sp.v_heads + h]));
        const st = s.ssm[(layer_i * sp.v_heads + h) * sp.width * sp.width ..][0 .. sp.width * sp.width];
        for (st) |*e| e.* *= g;
        const kk = k[h * sp.width ..][0..sp.width];
        const vv = v[h * sp.width ..][0..sp.width];
        const qq = q[h * sp.width ..][0..sp.width];
        var delta_v: [256]f32 = undefined;
        for (0..sp.width) |j| {
            var dot: f32 = 0;
            for (0..sp.width) |i| dot += st[j * sp.width + i] * kk[i];
            delta_v[j] = (vv[j] - dot) * beta;
        }
        for (0..sp.width) |j| for (0..sp.width) |i| {
            st[j * sp.width + i] += kk[i] * delta_v[j];
        };
        var ss: f32 = 0;
        for (0..sp.width) |j| {
            var dot: f32 = 0;
            for (0..sp.width) |i| dot += st[j * sp.width + i] * qq[i];
            yhead[h * sp.width + j] = dot * scale;
            const n = yhead[h * sp.width + j];
            ss += n * n;
        }
        const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(sp.width)) + sp.eps);
        for (0..sp.width) |j| {
            const n = yhead[h * sp.width + j] * inv * layer.ssm_norm[j];
            yhead[h * sp.width + j] = n * silu(z[h * sp.width + j]);
        }
    }
    try gem(layer.outm, yhead[0 .. sp.v_heads * sp.width], dst);
}

fn attend(s: *Model, layer_i: usize, layer: Layer, x: []const f32, dst: []f32) !void {
    const sp = s.spec;
    const qfull = s.scratch[0 .. sp.heads * sp.head * 2];
    const kk = s.scratch[qfull.len .. qfull.len + sp.kv * sp.head];
    const vv = s.scratch[qfull.len + kk.len .. qfull.len + kk.len + sp.kv * sp.head];
    try gem(layer.q, x, qfull);
    try gem(layer.k, x, kk);
    try gem(layer.v, x, vv);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(sp.head)));
    const group = sp.heads / sp.kv;
    for (0..sp.heads) |h| {
        const q = qfull[h * 2 * sp.head ..][0..sp.head];
        rms(q, layer.qn, sp.eps, q);
        rope(q, s.pos, sp.rope, sp.theta);
    }
    for (0..sp.kv) |h| {
        const k = kk[h * sp.head ..][0..sp.head];
        rms(k, layer.kn, sp.eps, k);
        rope(k, s.pos, sp.rope, sp.theta);
        const at = ((layer_i * sp.kv + h) * s.cap + s.pos) * sp.head;
        @memcpy(s.keys[at..][0..sp.head], k);
        @memcpy(s.values[at..][0..sp.head], vv[h * sp.head ..][0..sp.head]);
    }
    var ctx: [8192]f32 = undefined;
    for (0..sp.heads) |h| {
        const q = qfull[h * 2 * sp.head ..][0..sp.head];
        const kvh = h / group;
        var max: f32 = -std.math.inf(f32);
        const npos: usize = s.pos + 1;
        var scores: [64]f32 = undefined;
        if (npos > scores.len) return error.Qwen35ContextFull;
        for (0..npos) |p| {
            const key = s.keys[((layer_i * sp.kv + kvh) * s.cap + p) * sp.head ..][0..sp.head];
            var dot: f32 = 0;
            for (q, key) |a, b| dot += a * b;
            scores[p] = dot * scale;
            max = @max(max, scores[p]);
        }
        var sum: f32 = 0;
        for (scores[0..npos]) |*sc| {
            sc.* = @exp(sc.* - max);
            sum += sc.*;
        }
        const out = ctx[h * sp.head ..][0..sp.head];
        @memset(out, 0);
        for (0..npos) |p| {
            const val = s.values[((layer_i * sp.kv + kvh) * s.cap + p) * sp.head ..][0..sp.head];
            const w = scores[p] / sum;
            for (out, val) |*o, b| o.* += w * b;
        }
        const gate = qfull[h * 2 * sp.head + sp.head ..][0..sp.head];
        for (out, gate) |*o, g| o.* *= 1 / (1 + @exp(-g));
    }
    try gem(layer.o, ctx[0 .. sp.heads * sp.head], dst);
}

/// Run one token. Logits for the next token land in `logits`.
pub fn forward(s: *Model, token: u32) !void {
    const sp = s.spec;
    if (token >= sp.vocab or s.pos >= s.cap or sp.hidden > 4096) return error.Qwen35ContextFull;
    try gemv.readRow(s.embed, token, s.h);
    var xbuf: [4096]f32 = undefined;
    var ybuf: [4096]f32 = undefined;
    for (s.layers, 0..) |layer, i| {
        var residual: [4096]f32 = undefined;
        @memcpy(residual[0..sp.hidden], s.h);
        rms(s.h, layer.norm, sp.eps, xbuf[0..sp.hidden]);
        if (layer.linear) try delta(s, i, layer, xbuf[0..sp.hidden], ybuf[0..sp.hidden]) else try attend(s, i, layer, xbuf[0..sp.hidden], ybuf[0..sp.hidden]);
        for (s.h, ybuf[0..sp.hidden], residual[0..sp.hidden]) |*h, y, r| h.* = r + y;
        @memcpy(residual[0..sp.hidden], s.h);
        rms(s.h, layer.post, sp.eps, xbuf[0..sp.hidden]);
        const gate = s.scratch[0..sp.intermediate];
        const up = s.scratch[sp.intermediate .. sp.intermediate * 2];
        try gem(layer.ffn_gate, xbuf[0..sp.hidden], gate);
        try gem(layer.ffn_up, xbuf[0..sp.hidden], up);
        for (gate, up) |*gate_v, up_v| gate_v.* = silu(gate_v.*) * up_v;
        try gem(layer.ffn_down, gate, ybuf[0..sp.hidden]);
        for (s.h, ybuf[0..sp.hidden], residual[0..sp.hidden]) |*h, y, r| h.* = r + y;
    }
    rms(s.h, s.final, sp.eps, xbuf[0..sp.hidden]);
    try gem(s.embed, xbuf[0..sp.hidden], s.logits);
    s.pos += 1;
}

pub fn reset(m: *Model) void {
    @memset(m.conv_state, 0);
    @memset(m.ssm, 0);
    @memset(m.keys, 0);
    @memset(m.values, 0);
    m.pos = 0;
}

pub fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits, 0..) |v, i| if (v > logits[best]) {
        best = i;
    };
    return @intCast(best);
}

pub fn greedy(m: *Model, prompt: []const u32, out: []u32) !void {
    for (prompt) |tok| try forward(m, tok);
    for (out) |*tok| {
        tok.* = argmax(m.logits);
        try forward(m, tok.*);
    }
}

/// llama.cpp b1-a4e4ef8, CPU, `llama-completion -p Hello -n 16 --temp 0 -no-cnv`. Prompt token 9419.
const hello_ids = [_]u32{ 11, 271, 40, 1044, 4237, 264, 12654, 5148, 310, 10724, 279, 2702, 2695, 314, 264, 1918 };

test "Qwen3.5-0.8B Q4_K_M greedy Hello matches llama.cpp for the first eight tokens" {
    const path = "/tmp/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return;
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    var model = try open(std.testing.allocator, threaded.io(), path, 32);
    defer model.deinit(threaded.io());
    var got: [hello_ids.len]u32 = undefined;
    try greedy(&model, &.{9419}, &got);
    try std.testing.expectEqualSlices(u32, hello_ids[0..8], got[0..8]);
}
