//! The 96 GB VGM carve-out measured on DESKTOP-F7JEG1T (Radeon 8060S, gfx1151, HIP SDK 7.2).
const std = @import("std");

const gib: u64 = 1 << 30;

/// BIOS VGM set to 96 GB.
pub const carve_96: u64 = 96 * gib;
/// hipInfo totalGlobalMem, 107.87 GB. OS-visible RAM (31.6 GB) is not a cap.
pub const visible_96: u64 = (10787 * gib) / 100;
/// hipMemGetInfo free, 107.72 GB, on that same boot.
pub const free_96: u64 = (10772 * gib) / 100;

/// The HIP-visible pool for a dedicated window in the measured 96 GB band, or null for any other size.
pub fn visiblePool(carve_out: u64) ?u64 {
    const slack = gib;
    if (carve_out + slack < carve_96 or carve_out > carve_96 + slack) return null;
    return visible_96;
}

/// Planning assumption for one FP8 compressed-KV token: 61 layers, 512 kv-lora + 64 rope, one byte each.
pub const kv_per_token: u64 = 61 * (512 + 64);
pub const scratch: u64 = 512 << 20;

pub const Edge = struct {
    weight: u64,
    headroom: u64,
    kv_tokens: u64,
    /// True when the pack is in the 99–107 GB band against this pool.
    edge: bool,
    fits: bool,
};

/// Headroom for an abliterated lecore-VQ DeepSeek-V4.1-Flash-1017 pack. Weights stay quantized.
pub fn ds41(weight: u64) Edge {
    const headroom = free_96 -| weight -| scratch;
    const tokens = if (kv_per_token == 0) 0 else headroom / kv_per_token;
    const low = 99 * gib;
    const high = 107 * gib + gib;
    return .{
        .weight = weight,
        .headroom = headroom,
        .kv_tokens = tokens,
        .edge = weight >= low and weight <= high,
        .fits = weight <= visible_96 and headroom > 0,
    };
}

test "a 96 GB VGM carve-out is the measured 107.87 GB HIP pool, not OS RAM" {
    try std.testing.expectEqual(visible_96, visiblePool(carve_96).?);
    try std.testing.expect(visiblePool(4 * gib) == null);
    try std.testing.expect(visiblePool(64 * gib) == null);
    const os_ram = (316 * gib) / 10; // 31.6 GB still visible to Windows
    try std.testing.expect(visible_96 > os_ram);
    try std.testing.expect(visible_96 > carve_96);
    const shown = @as(f64, @floatFromInt(visible_96)) / @as(f64, gib);
    try std.testing.expect(shown > 107.86 and shown < 107.88);
}

test "a 99–107 GB abliterated DS4.1 VQ pack is at the edge of the 107.72 GB free pool" {
    const low = ds41(99 * gib);
    const high = ds41(107 * gib);
    try std.testing.expect(low.edge and high.edge);
    try std.testing.expect(low.fits and high.fits);
    try std.testing.expect(low.headroom > high.headroom);
    try std.testing.expect(low.kv_tokens > high.kv_tokens);
    try std.testing.expect(high.headroom < 2 * gib); // under 2 GB before the KV bytes run out
    try std.testing.expect(!ds41(visible_96 + gib).fits);
    // FP8 KV only: 61 layers * 576 bytes. Not a BF16 weight path.
    try std.testing.expectEqual(@as(u64, 35136), kv_per_token);
}
