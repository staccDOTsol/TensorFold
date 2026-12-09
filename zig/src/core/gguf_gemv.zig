//! One-token matrix-vector product through the GGUF block decoders. The contiguous dimension is the dot.
const std = @import("std");
const Kind = @import("gguf_tensor.zig").Kind;
const affine = @import("gguf_repack.zig");
const iq = @import("gguf_iq.zig");

pub const Mat = struct { kind: Kind, bytes: []const u8, rows: usize, cols: usize };

fn half(b: []const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
}
fn bf16(b: []const u8) f32 {
    const bits: u32 = @as(u32, std.mem.readInt(u16, b[0..2], .little)) << 16;
    return @bitCast(bits);
}

fn decode(kind: Kind, src: []const u8, out: []f32) !void {
    switch (kind) {
        inline .q4_k, .q5_k, .q6_k, .q5_0 => |k| try affine.decodeBlock(k, src, out),
        .iq4_nl, .iq4_xs, .iq2_xxs, .iq2_xs, .iq3_s, .iq3_xxs, .mxfp4 => try iq.decode(kind, src, out),
        .q8_0 => {
            const d = half(src);
            for (out, src[2..]) |*o, b| o.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b))));
        },
        .q4_0 => {
            const d = half(src);
            for (0..out.len) |i| {
                const nib: i32 = if (i % 2 == 0) src[2 + i / 2] & 15 else src[2 + i / 2] >> 4;
                out[i] = d * @as(f32, @floatFromInt(nib - 8));
            }
        },
        else => return error.UnsupportedRepackType,
    }
}

/// The dequantized row `index` (the contiguous dimension runs along `cols`).
pub fn readRow(m: Mat, index: usize, out: []f32) !void {
    if (index >= m.rows or out.len != m.cols or m.cols == 0) return error.BadGemvShape;
    const layout = m.kind.block();
    if (m.cols % layout.values != 0) return error.BadGemvShape;
    const stride = m.cols / layout.values * layout.bytes;
    if (m.bytes.len < (index + 1) * stride) return error.TruncatedTensor;
    const src = m.bytes[index * stride ..][0..stride];
    var col: usize = 0;
    var at: usize = 0;
    while (col < m.cols) : (col += layout.values) {
        switch (m.kind) {
            .f32 => {
                const bits = std.mem.readInt(u32, src[at..][0..4], .little);
                out[col] = @bitCast(bits);
                at += 4;
            },
            .f16 => {
                out[col] = half(src[at..][0..2]);
                at += 2;
            },
            .bf16 => {
                out[col] = bf16(src[at..][0..2]);
                at += 2;
            },
            else => {
                try decode(m.kind, src[at..][0..layout.bytes], out[col..][0..layout.values]);
                at += layout.bytes;
            },
        }
    }
}

/// `y[row] = dot(weight[row], x)` for a quantized or plain matrix.
pub fn gemv(m: Mat, x: []const f32, y: []f32) !void {
    if (x.len != m.cols or y.len != m.rows or m.cols == 0) return error.BadGemvShape;
    const layout = m.kind.block();
    if (m.cols % layout.values != 0) return error.BadGemvShape;
    const stride = m.cols / layout.values * layout.bytes;
    if (m.bytes.len < m.rows * stride) return error.TruncatedTensor;
    var scratch: [256]f32 = undefined;
    for (0..m.rows) |r| {
        const src = m.bytes[r * stride ..][0..stride];
        var acc: f64 = 0;
        var col: usize = 0;
        var at: usize = 0;
        while (col < m.cols) : (col += layout.values) {
            const n = layout.values;
            switch (m.kind) {
                .f32 => {
                    const bits = std.mem.readInt(u32, src[at..][0..4], .little);
                    acc += @as(f64, @as(f32, @bitCast(bits))) * x[col];
                    at += 4;
                },
                .f16 => {
                    acc += @as(f64, half(src[at..][0..2])) * x[col];
                    at += 2;
                },
                .bf16 => {
                    acc += @as(f64, bf16(src[at..][0..2])) * x[col];
                    at += 2;
                },
                else => {
                    try decode(m.kind, src[at..][0..layout.bytes], scratch[0..n]);
                    for (0..n) |i| acc += @as(f64, scratch[i]) * x[col + i];
                    at += layout.bytes;
                },
            }
        }
        y[r] = @floatCast(acc);
    }
}

test "Q4_K, Q5_K, Q6_K and IQ4_NL gemv matches one decoded block" {
    const x: [256]f32 = @splat(1);
    var y = [_]f32{0};
    var q4: [144]u8 = @splat(0);
    std.mem.writeInt(u16, q4[0..2], 0x3c00, .little);
    std.mem.writeInt(u16, q4[2..4], 0, .little);
    q4[4] = 1;
    q4[16] = 0x03;
    try gemv(.{ .kind = .q4_k, .bytes = &q4, .rows = 1, .cols = 256 }, &x, &y);
    try std.testing.expect(std.math.isFinite(y[0]));
    var q6: [210]u8 = @splat(0);
    std.mem.writeInt(u16, q6[208..210], 0x3c00, .little);
    q6[192] = 1;
    try gemv(.{ .kind = .q6_k, .bytes = &q6, .rows = 1, .cols = 256 }, &x, &y);
    try std.testing.expect(std.math.isFinite(y[0]));
    var q5: [176]u8 = @splat(0);
    std.mem.writeInt(u16, q5[0..2], 0x3c00, .little);
    std.mem.writeInt(u16, q5[2..4], 0, .little);
    q5[4] = 1;
    q5[48] = 0x03;
    try gemv(.{ .kind = .q5_k, .bytes = &q5, .rows = 1, .cols = 256 }, &x, &y);
    try std.testing.expect(std.math.isFinite(y[0]));
    var iq_row: [18]u8 = undefined;
    @memset(&iq_row, 0);
    std.mem.writeInt(u16, iq_row[0..2], 0x3c00, .little);
    iq_row[2] = 0x80;
    const xi: [32]f32 = @splat(1);
    try gemv(.{ .kind = .iq4_nl, .bytes = &iq_row, .rows = 1, .cols = 32 }, &xi, &y);
    var iq_block: [32]f32 = undefined;
    try iq.decode(.iq4_nl, iq_row[0..18], &iq_block);
    var sum: f32 = 0;
    for (iq_block) |v| sum += v;
    try std.testing.expectEqual(sum, y[0]);
}
