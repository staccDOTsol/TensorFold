//! Quantized weights expanded on the fly. gfx1151 has no FP8 or MXFP4 tensor cores, so these
//! values are what a HIP kernel multiplies after the decode. Full-precision checkpoints are not a path here.
const std = @import("std");

pub const Kind = enum { fp8_e4m3, mxfp4, gguf_q8_0, gguf_q4_k, gguf_iq4_nl, lecore_vq };

/// RDNA 3.5 does not run these formats in hardware. Every one is decoded, then used as f32.
pub fn nativeOnRdna35(kind: Kind) bool {
    _ = kind;
    return false;
}

/// OCP E4M3 (the same mapping as core/exlr8_codec.zig e4m3Value). 0x7F and 0xFF are NaN.
pub fn e4m3(code: u8) f32 {
    const e: u5 = @intCast((code >> 3) & 15);
    const m: f32 = @floatFromInt(code & 7);
    const v: f32 = if (e == 15 and code & 7 == 7)
        std.math.nan(f32)
    else if (e == 0)
        m * 0x1p-9
    else
        (8 + m) * std.math.ldexp(@as(f32, 1), @as(i32, e) - 10);
    return if (code & 0x80 != 0) -v else v;
}

/// OCP float4 E2M1 magnitude. Bit 3 is the sign.
pub fn e2m1(code: u8) f32 {
    const mag = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = mag[code & 7];
    return if (code & 8 != 0) -v else v;
}

/// UE8M0 scale: 2^(byte - 127). 255 is NaN.
pub fn ue8m0(byte: u8) f32 {
    if (byte == 255) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1), @as(i32, byte) - 127);
}

/// One MXFP4 block: scale byte, then 16 bytes (low nibble first) of E2M1 codes. 32 values.
pub fn mxfp4(block: []const u8, out: []f32) error{Truncated}!void {
    if (block.len < 17 or out.len < 32) return error.Truncated;
    const scale = ue8m0(block[0]);
    for (0..16) |i| {
        const byte = block[1 + i];
        out[i] = scale * e2m1(byte & 15);
        out[16 + i] = scale * e2m1(byte >> 4);
    }
}

fn halfToF32(bytes: []const u8) f32 {
    const h = std.mem.readInt(u16, bytes[0..2], .little);
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exp: u32 = (h >> 10) & 0x1f;
    const frac: u32 = h & 0x3ff;
    if (exp == 0) {
        if (frac == 0) return @bitCast(sign);
        var f = frac;
        var e: i32 = 127 - 14;
        while (f & 0x400 == 0) {
            f <<= 1;
            e -= 1;
        }
        const bits = sign | (@as(u32, @intCast(e)) << 23) | ((f & 0x3ff) << 13);
        return @bitCast(bits);
    }
    if (exp == 31) return @bitCast(sign | 0x7f800000 | (frac << 13));
    const bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    return @bitCast(bits);
}

/// GGUF Q8_0: f16 scale, then 32 int8 codes.
pub fn q8_0(block: []const u8, out: []f32) error{Truncated}!void {
    if (block.len < 34 or out.len < 32) return error.Truncated;
    const d = halfToF32(block);
    for (0..32) |i| out[i] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(block[2 + i]))));
}

/// llama.cpp IQ4_NL codebook (ikawrakow). Block: f16 scale, then 16 bytes, low nibble first.
const iq4nl = [16]i16{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

pub fn iq4Nl(block: []const u8, out: []f32) error{Truncated}!void {
    if (block.len < 18 or out.len < 32) return error.Truncated;
    const d = halfToF32(block);
    for (0..16) |i| {
        const byte = block[2 + i];
        out[i] = d * @as(f32, @floatFromInt(iq4nl[byte & 15]));
        out[16 + i] = d * @as(f32, @floatFromInt(iq4nl[byte >> 4]));
    }
}

/// GGUF Q4_K, one 256-wide block (144 bytes). Same scale layout as families/ling/cpu_gguf_q4k.zig.
pub fn q4k(block: []const u8, out: []f32) error{Truncated}!void {
    if (block.len < 144 or out.len < 256) return error.Truncated;
    const d = halfToF32(block);
    const m = halfToF32(block[2..]);
    const q = block[4..16];
    var scales: [8]f32 = undefined;
    var biases: [8]f32 = undefined;
    inline for (0..4) |grp| {
        scales[grp] = d * @as(f32, @floatFromInt(q[grp] & 63));
        biases[grp] = -m * @as(f32, @floatFromInt(q[grp + 4] & 63));
    }
    inline for (4..8) |grp| {
        const s: u8 = (q[grp + 4] & 15) | ((q[grp - 4] >> 6) << 4);
        const mn: u8 = (q[grp + 4] >> 4) | ((q[grp] >> 6) << 4);
        scales[grp] = d * @as(f32, @floatFromInt(s));
        biases[grp] = -m * @as(f32, @floatFromInt(mn));
    }
    for (0..4) |chunk| {
        const qs = block[16 + chunk * 32 ..][0..32];
        const lo = 2 * chunk;
        const hi = lo + 1;
        for (0..32) |i| {
            out[chunk * 64 + i] = scales[lo] * @as(f32, @floatFromInt(qs[i] & 0xf)) + biases[lo];
            out[chunk * 64 + 32 + i] = scales[hi] * @as(f32, @floatFromInt(qs[i] >> 4)) + biases[hi];
        }
    }
}

/// One decoded Lecore weight. The DQVL blob reader is `core/lecore_vq.zig`; this is `codebook[index] * gain` for one lane.
pub fn lecoreVq(index: u16, bits: u8, codebook: []const f32) error{ Bits, MissingCodebook, Index }!f32 {
    if (bits < 10 or bits > 13) return error.Bits;
    const n: usize = @as(usize, 1) << @intCast(bits);
    if (codebook.len < n) return error.MissingCodebook;
    if (index >= n) return error.Index;
    return codebook[index];
}

/// Eight lanes of one Lecore group: `out[d] = codebook[d] * gain`.
pub fn lecoreGroup(code: *const [8]f32, gain: f32, out: *[8]f32) void {
    for (out, code) |*o, c| o.* = c * gain;
}

fn halfBytes(h: u16) [2]u8 {
    return std.mem.toBytes(h);
}

test "dequant: E4M3 and E2M1 match the known codes, and RDNA 3.5 runs none of them natively" {
    try std.testing.expectEqual(@as(f32, 1), e4m3(0x38));
    try std.testing.expectEqual(@as(f32, -1), e4m3(0xB8));
    try std.testing.expect(std.math.isNan(e4m3(0x7F)));
    try std.testing.expectEqual(@as(f32, 0.5), e2m1(1));
    try std.testing.expectEqual(@as(f32, -6), e2m1(8 | 7));
    try std.testing.expectEqual(@as(f32, 1), ue8m0(127));
    for (std.enums.values(Kind)) |k| try std.testing.expect(!nativeOnRdna35(k));
}

test "dequant: an MXFP4 block and a Q8_0 block expand on the fly" {
    var mx: [17]u8 = std.mem.zeroes([17]u8);
    mx[0] = 127;
    mx[1] = 6; // low nibble 6 is +4, high nibble 0
    var got: [32]f32 = undefined;
    try mxfp4(&mx, &got);
    try std.testing.expectEqual(@as(f32, 4), got[0]);
    try std.testing.expectEqual(@as(f32, 0), got[16]);
    var q8: [34]u8 = undefined;
    q8[0..2].* = halfBytes(0x3C00);
    q8[2] = 3;
    q8[3] = @bitCast(@as(i8, -2));
    @memset(q8[4..], 0);
    try q8_0(&q8, &got);
    try std.testing.expectEqual(@as(f32, 3), got[0]);
    try std.testing.expectEqual(@as(f32, -2), got[1]);
}

test "dequant: Q4_K and IQ4_NL blocks, and lecore VQ refuses a missing codebook" {
    var block: [144]u8 = std.mem.zeroes([144]u8);
    block[0..2].* = halfBytes(0x3C00);
    block[2..4].* = halfBytes(0x3C00);
    block[4] = 1; // group-0 scale 1, min 0
    block[16] = 0x03; // low nibble 3
    var got: [256]f32 = undefined;
    try q4k(&block, &got);
    try std.testing.expectEqual(@as(f32, 3), got[0]);
    try std.testing.expectEqual(@as(f32, 0), got[1]);
    var iq: [18]u8 = undefined;
    iq[0..2].* = halfBytes(0x3C00);
    @memset(iq[2..], 0);
    iq[2] = 0x80; // low nibble 0 is -127, high nibble 8 is +1
    var row: [32]f32 = undefined;
    try iq4Nl(&iq, &row);
    try std.testing.expectEqual(@as(f32, -127), row[0]);
    try std.testing.expectEqual(@as(f32, 1), row[16]);
    try std.testing.expectError(error.MissingCodebook, lecoreVq(0, 10, &.{}));
    try std.testing.expectError(error.Bits, lecoreVq(0, 8, &.{ 1, 2, 3 }));
    var book: [1024]f32 = std.mem.zeroes([1024]f32);
    book[7] = 1.5;
    try std.testing.expectEqual(@as(f32, 1.5), try lecoreVq(7, 10, &book));
    var group: [8]f32 = .{ 1, 0, -2, 0, 0, 0, 0, 4 };
    var got8: [8]f32 = undefined;
    lecoreGroup(&group, 0.5, &got8);
    try std.testing.expectEqual(@as(f32, 0.5), got8[0]);
    try std.testing.expectEqual(@as(f32, -1), got8[2]);
    try std.testing.expectEqual(@as(f32, 2), got8[7]);
}
