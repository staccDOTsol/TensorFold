//! MXFP4 E2M1 magnitudes and UE8M0 scales, shared by safetensors packs and GGUF blocks.
const std = @import("std");

pub const Order = enum { low_first, high_first };
pub const group = 32;

/// The finite UE8M0 code denotes 2^(code-127); 255 is the reserved NaN scale.
pub fn scale64(code: u8) error{BadMxfp4Scale}!f64 {
    if (code == 255) return error.BadMxfp4Scale;
    return @bitCast((@as(u64, code) + 896) << 52);
}

pub fn code64(code: u8) f64 {
    const magnitude = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const value = magnitude[code & 7];
    return if (code & 8 != 0) -value else value;
}

pub fn nibble(byte: u8, column: usize, order: Order) u8 {
    const low = (column % 2 == 0) == (order == .low_first);
    return if (low) byte & 15 else byte >> 4;
}

/// Decode as FP64, preserving signed zero and finite products beyond FP32's range. No checkpoint is requantized.
pub fn decodeBlock(bytes: *const [16]u8, scale: u8, order: Order, out: *[32]f64) !void {
    const factor = try scale64(scale);
    for (out, 0..) |*value, i| value.* = code64(nibble(bytes[i / 2], i, order)) * factor;
}
