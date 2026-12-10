//! DeepSeek-V4.1's indexer top-512 (deepseek_v41/topk512.hip, a 1,024-thread block a row) and MoE route (route.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// The indices a row keeps, and the threads of the block that ranks it.
pub const keep = 512;
pub const block = 1024;

pub const Fns = struct {
    topk512: Function,
    route_backbone: Function,
    route_drafter: Function,
    backbone_gate_bf16: Function,
    vq_v2_project: Function,
    vq_v2_swiglu: Function,
    vq_v2_reduce6: Function,

    pub fn load(m: Module, route_m: Module) Error!Fns {
        return .{
            .topk512 = try m.function("tf_dsv41_topk512"),
            .route_backbone = try route_m.function("tf_dsv41_route_select_backbone"),
            .route_drafter = try route_m.function("tf_dsv41_route_select_drafter"),
            .backbone_gate_bf16 = try route_m.function("tf_dsv41_backbone_gate_bf16"),
            .vq_v2_project = try route_m.function("tf_dsv41_vq_v2_project"),
            .vq_v2_swiglu = try route_m.function("tf_dsv41_vq_v2_swiglu"),
            .vq_v2_reduce6 = try route_m.function("tf_dsv41_vq_v2_reduce6"),
        };
    }
};

/// At least one row of at least one score, each within an int: rows a grid's x, a row's indices int32 outputs.
pub fn fits(rows: usize, width: usize) bool {
    return rows > 0 and width > 0 and rows <= std.math.maxInt(c_int) and width <= std.math.maxInt(c_int);
}

/// selected [rows, 512] int32: row r's top min(512, visible[r]) of scores [rows, width] fp32 (fault 0 when served).
pub fn topk512(l: *const Launcher, scores: u64, visible: u64, selected: u64, rows: usize, width: usize, fault: c_int, s: S) Error!void {
    if (!fits(rows, width) or fault < 0 or fault > 4) return invalid("dsv41 topk512");
    var a: Args = .{};
    try a.add(scores);
    try a.add(visible);
    try a.add(selected);
    try a.add(@as(u32, @intCast(width)));
    try a.add(fault);
    try l.go(l.dsv41.topk512, dim(rows, 1, 1), dim(block, 1, 1), 0, s, &a);
}

/// The MoE route's two widths: the backbone's 384 experts and 6 picks, the drafter's 128 and 3.
pub const Route = enum {
    backbone,
    drafter,

    pub fn experts(v: Route) usize {
        return if (v == .backbone) 384 else 128;
    }

    pub fn picks(v: Route) usize {
        return if (v == .backbone) 6 else 3;
    }
};

/// The rows a route block holds, a wave each.
pub const route_rows = 8;

/// At least one row, within an int, and 1 to the variant's picks a row.
pub fn routeFits(v: Route, rows: usize, topk: usize) bool {
    return rows > 0 and rows <= std.math.maxInt(c_int) and topk > 0 and topk <= v.picks();
}

/// pick and wts [rows, topk]: the top-k of sqrt(softplus(logits[r])) + bias (bias_vl where image[r] != 0), -1 none.
pub fn route(l: *const Launcher, v: Route, logits: u64, bias: u64, bias_vl: u64, image: u64, pick: u64, wts: u64, rows: usize, topk: usize, scale: f32, eps: f32, fault: c_int, s: S) Error!void {
    if (!routeFits(v, rows, topk) or fault < 0 or fault > 4) return invalid("dsv41 route");
    var a: Args = .{};
    try a.add(logits);
    try a.add(bias);
    try a.add(bias_vl);
    try a.add(image);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(topk)));
    try a.add(scale);
    try a.add(eps);
    try a.add(pick);
    try a.add(wts);
    try a.add(fault);
    const f = if (v == .backbone) l.dsv41.route_backbone else l.dsv41.route_drafter;
    try l.go(f, dim(util.cdiv(rows, route_rows), 1, 1), dim(route_rows * 32, 1, 1), 0, s, &a);
}

test "dsv41 topk512 launches: a row a block, any width whose indices an int32 holds" {
    try std.testing.expect(fits(1, 1) and fits(8192, 1 << 20) and fits(1, std.math.maxInt(c_int)));
    try std.testing.expect(!fits(0, 512) and !fits(1, 0) and !fits(@as(usize, std.math.maxInt(c_int)) + 1, 512));
    try std.testing.expect(!fits(1, @as(usize, std.math.maxInt(c_int)) + 1));
}

test "dsv41 route launches: rows within an int, 1 to the variant's picks" {
    try std.testing.expect(routeFits(.backbone, 1, 6) and routeFits(.drafter, 8192, 3) and routeFits(.backbone, 1, 1));
    try std.testing.expect(!routeFits(.backbone, 0, 6) and !routeFits(.backbone, 1, 7) and !routeFits(.drafter, 1, 4));
    try std.testing.expect(!routeFits(.drafter, 1, 0) and !routeFits(.backbone, @as(usize, std.math.maxInt(c_int)) + 1, 6));
}

/// Standalone strict FP32 DQVL v2 expert projection. Host must validate a complete DQVQ payload
/// (d=8, 2048 codes), matching these backbone shapes, before enqueueing the device pointer.
pub fn vqV2Project(l: *const Launcher, payload: u64, rows: usize, cols: usize, input: u64, output: u64, s: S) Error!void {
    if (!vqV2Fits(rows, cols) or payload == 0 or input == 0 or output == 0 or input == output)
        return invalid("dsv41 VQ v2 projection");
    var a: Args = .{};
    try a.add(payload);
    try a.add(@as(u32, @intCast(rows)));
    try a.add(@as(u32, @intCast(cols)));
    try a.add(input);
    try a.add(output);
    try l.go(l.dsv41.vq_v2_project, dim(util.cdiv(rows, 64), 1, 1), dim(64, 1, 1), 0, s, &a);
}

pub fn vqV2SwiGLU(l: *const Launcher, gate: u64, up: u64, output: u64, s: S) Error!void {
    if (gate == 0 or up == 0 or output == 0 or output == gate or output == up)
        return invalid("dsv41 VQ v2 activation");
    var a: Args = .{};
    try a.add(gate);
    try a.add(up);
    try a.add(output);
    try a.add(@as(u32, 2304));
    try l.go(l.dsv41.vq_v2_swiglu, dim(36, 1, 1), dim(64, 1, 1), 0, s, &a);
}

fn vqV2Fits(rows: usize, cols: usize) bool {
    return (rows == 2304 and cols == 5120) or (rows == 5120 and cols == 2304);
}

test "dsv41 packed backbone projection shapes are exact" {
    try std.testing.expect(vqV2Fits(2304, 5120) and vqV2Fits(5120, 2304));
    try std.testing.expect(!vqV2Fits(1, 5120) and !vqV2Fits(5120, 5120));
}

/// Combine six contiguous backbone expert outputs [6, 5120] in stable pick order.
pub fn vqV2Reduce6(l: *const Launcher, experts: u64, weights: u64, output: u64, s: S) Error!void {
    if (experts == 0 or weights == 0 or output == 0 or output == experts or output == weights)
        return invalid("dsv41 VQ v2 combine");
    var a: Args = .{};
    try a.add(experts);
    try a.add(weights);
    try a.add(output);
    try l.go(l.dsv41.vq_v2_reduce6, dim(80, 1, 1), dim(64, 1, 1), 0, s, &a);
}

/// Layer gate and router for the text backbone. Each row supplies one normalized token;
/// image_flags must be all zero. Callers retain all buffers until this stream completes.
pub fn backboneGateRouteText(l: *const Launcher, gate: u64, input: u64, logits: u64, bias: u64, image_flags: u64, picks: u64, weights: u64, rows: usize, scale: f32, s: S) Error!void {
    if (rows == 0 or rows > 65535 or !std.math.isFinite(scale) or scale <= 0)
        return invalid("dsv41 backbone gate rows or scale");
    const addresses = [_]u64{ gate, input, logits, bias, image_flags, picks, weights };
    for (addresses, 0..) |p, i| {
        if (p == 0) return invalid("dsv41 backbone gate address");
        for (addresses[0..i]) |q| if (p == q) return invalid("dsv41 backbone gate alias");
    }
    var a: Args = .{};
    try a.add(gate);
    try a.add(input);
    try a.add(logits);
    try a.add(@as(u32, @intCast(rows)));
    try l.go(l.dsv41.backbone_gate_bf16, dim(6, rows, 1), dim(64, 1, 1), 0, s, &a);
    try route(l, .backbone, logits, bias, bias, image_flags, picks, weights, rows, 6, scale, 1.0e-20, 0, s);
}
