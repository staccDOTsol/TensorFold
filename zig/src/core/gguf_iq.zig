//! IQ and MXFP4 block decode. The grids and the scale packing are ggml's (ggml-quants.c).
const std = @import("std");
const Kind = @import("gguf_tensor.zig").Kind;
const grid = @import("gguf_iq_grid.zig");
const mx = @import("mxfp4_codec.zig");

const iq4nl = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
const kmask = [8]u8{ 1, 2, 4, 8, 16, 32, 64, 128 };

fn half(b: []const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
}
fn u16at(b: []const u8, at: usize) u16 {
    return std.mem.readInt(u16, b[at..][0..2], .little);
}
fn le8(v: u64) [8]u8 {
    var o: [8]u8 = undefined;
    std.mem.writeInt(u64, &o, v, .little);
    return o;
}
fn le4(v: u32) [4]u8 {
    var o: [4]u8 = undefined;
    std.mem.writeInt(u32, &o, v, .little);
    return o;
}
fn mag(byte: u8, signs: u8, j: usize) f32 {
    const m: f32 = @floatFromInt(byte);
    return if (signs & kmask[j] != 0) -m else m;
}

/// One block of an IQ or MXFP4 tensor, matching ggml's row dequant for that block.
pub fn decode(kind: Kind, src: []const u8, out: []f32) !void {
    const b = kind.block();
    if (src.len != b.bytes or out.len != b.values) return error.InvalidBlockLength;
    switch (kind) {
        .iq4_nl => iq4Nl(src, out),
        .iq4_xs => iq4Xs(src, out),
        .iq2_xxs => iq2Xxs(src, out),
        .iq2_xs => iq2Xs(src, out),
        .iq3_s => iq3S(src, out),
        .iq3_xxs => iq3Xxs(src, out),
        .mxfp4 => try mxfp4(src, out),
        else => return error.UnsupportedRepackType,
    }
}

fn iq4Nl(src: []const u8, out: []f32) void {
    const d = half(src);
    for (0..16) |j| {
        const byte = src[2 + j];
        out[j] = d * @as(f32, @floatFromInt(iq4nl[byte & 15]));
        out[16 + j] = d * @as(f32, @floatFromInt(iq4nl[byte >> 4]));
    }
}

fn iq4Xs(src: []const u8, out: []f32) void {
    const d = half(src);
    const scales_h = u16at(src, 2);
    var qs = src[8..];
    for (0..8) |ib| {
        const low: u16 = (src[4 + ib / 2] >> @intCast(4 * (ib % 2))) & 0xf;
        const high: u16 = (scales_h >> @intCast(2 * ib)) & 3;
        const ls: i32 = @as(i32, low | (high << 4)) - 32;
        const dl = d * @as(f32, @floatFromInt(ls));
        for (0..16) |j| {
            const byte = qs[j];
            out[ib * 32 + j] = dl * @as(f32, @floatFromInt(iq4nl[byte & 15]));
            out[ib * 32 + 16 + j] = dl * @as(f32, @floatFromInt(iq4nl[byte >> 4]));
        }
        qs = qs[16..];
    }
}

fn iq2Xxs(src: []const u8, out: []f32) void {
    const d = half(src);
    const qs = src[2..];
    for (0..8) |ib| {
        const aux0 = std.mem.readInt(u32, qs[ib * 8 ..][0..4], .little);
        const aux1 = std.mem.readInt(u32, qs[ib * 8 + 4 ..][0..4], .little);
        const db = d * (@as(f32, @floatFromInt(aux1 >> 28)) + 0.5) * 0.25;
        const aux8 = std.mem.toBytes(aux0);
        for (0..4) |l| {
            const word = le8(grid.iq2xxs_grid[aux8[l]]);
            const signs = grid.ksigns_iq2xs[(aux1 >> @intCast(7 * l)) & 127];
            for (0..8) |j| out[ib * 32 + l * 8 + j] = db * mag(word[j], signs, j);
        }
    }
}

fn iq2Xs(src: []const u8, out: []f32) void {
    const d = half(src);
    const scales = src[2 + 64 ..];
    for (0..8) |ib| {
        const db0 = d * (@as(f32, @floatFromInt(scales[ib] & 0xf)) + 0.5) * 0.25;
        const db1 = d * (@as(f32, @floatFromInt(scales[ib] >> 4)) + 0.5) * 0.25;
        for (0..4) |l| {
            const code = u16at(src, 2 + (ib * 4 + l) * 2);
            const word = le8(grid.iq2xs_grid[code & 511]);
            const signs = grid.ksigns_iq2xs[code >> 9];
            const db = if (l < 2) db0 else db1;
            for (0..8) |j| out[ib * 32 + l * 8 + j] = db * mag(word[j], signs, j);
        }
    }
}

fn iq3S(src: []const u8, out: []f32) void {
    const d = half(src);
    var qs = src[2..];
    var qh = src[2 + 64 ..];
    var signs = src[2 + 64 + 8 ..];
    var at: usize = 0;
    var ib: usize = 0;
    while (ib < 8) : (ib += 2) {
        const db1 = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, src[2 + 64 + 8 + 32 + ib / 2] & 0xf)));
        const db2 = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, src[2 + 64 + 8 + 32 + ib / 2] >> 4)));
        for (0..4) |l| {
            const g1 = le4(grid.iq3s_grid[qs[2 * l] | ((@as(u32, qh[0]) << @intCast(8 - 2 * l)) & 256)]);
            const g2 = le4(grid.iq3s_grid[qs[2 * l + 1] | ((@as(u32, qh[0]) << @intCast(7 - 2 * l)) & 256)]);
            for (0..4) |j| {
                out[at + j] = db1 * mag(g1[j], signs[l], j);
                out[at + 4 + j] = db1 * mag(g2[j], signs[l], j + 4);
            }
            at += 8;
        }
        qs = qs[8..];
        signs = signs[4..];
        for (0..4) |l| {
            const g1 = le4(grid.iq3s_grid[qs[2 * l] | ((@as(u32, qh[1]) << @intCast(8 - 2 * l)) & 256)]);
            const g2 = le4(grid.iq3s_grid[qs[2 * l + 1] | ((@as(u32, qh[1]) << @intCast(7 - 2 * l)) & 256)]);
            for (0..4) |j| {
                out[at + j] = db2 * mag(g1[j], signs[l], j);
                out[at + 4 + j] = db2 * mag(g2[j], signs[l], j + 4);
            }
            at += 8;
        }
        qh = qh[2..];
        qs = qs[8..];
        signs = signs[4..];
    }
}

fn iq3Xxs(src: []const u8, out: []f32) void {
    const d = half(src);
    var qs = src[2..];
    const scales = src[2 + 64 ..];
    var at: usize = 0;
    for (0..8) |ib| {
        const aux = std.mem.readInt(u32, scales[ib * 4 ..][0..4], .little);
        const db = d * (@as(f32, @floatFromInt(aux >> 28)) + 0.5) * 0.5;
        for (0..4) |l| {
            const signs = grid.ksigns_iq2xs[(aux >> @intCast(7 * l)) & 127];
            const g1 = le4(grid.iq3xxs_grid[qs[2 * l]]);
            const g2 = le4(grid.iq3xxs_grid[qs[2 * l + 1]]);
            for (0..4) |j| {
                out[at + j] = db * mag(g1[j], signs, j);
                out[at + 4 + j] = db * mag(g2[j], signs, j + 4);
            }
            at += 8;
        }
        qs = qs[8..];
    }
}

fn mxfp4(src: []const u8, out: []f32) !void {
    var wide: [32]f64 = undefined;
    try mx.decodeBlock(src[1..17], src[0], .low_first, &wide);
    for (out, wide) |*dst, src64| dst.* = @floatCast(src64);
}

test "iq4_nl dequant matches the ggml codebook at scale 1" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3c00, .little);
    @memset(block[2..], 0);
    block[2] = 0x80;
    var out: [32]f32 = undefined;
    try decode(.iq4_nl, &block, &out);
    try std.testing.expectEqual(@as(f32, -127), out[0]);
    try std.testing.expectEqual(@as(f32, 1), out[16]);
}

test "q6_k stays on the affine decoder and a zero high-plane is scale times code minus 32" {
    const affine = @import("gguf_repack.zig");
    var block: [210]u8 = std.mem.zeroes([210]u8);
    std.mem.writeInt(u16, block[208..210], 0x3c00, .little);
    block[192] = 1;
    block[0] = 0x01;
    var out: [256]f32 = undefined;
    try affine.decodeBlock(.q6_k, &block, &out);
    try std.testing.expectEqual(@as(f32, -31), out[0]);
}
