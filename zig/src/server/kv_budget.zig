//! DeepSeek-V4.1 KV budgets. infmem and hrr are recorded and do not replace the cache.

const std = @import("std");

pub const Mode = enum {
    exact,
    fp8,
    q8,
    q4,
    window,
    spill,
    infmem,
    hrr,

    pub fn experimental(self: Mode) bool {
        return self == .infmem or self == .hrr;
    }

    /// No mode here swaps the served attention cache.
    pub fn changesLiveCache(self: Mode) bool {
        _ = self;
        return false;
    }
};

pub const gib: u64 = 1 << 30;

/// 107.87 GiB, rounded to the nearest byte.
pub const strix_pool_bytes: u64 = 115824530555;
/// Card figure: 103.43 GB decimal, 96.33 GiB. The card's 96.32 GiB is the same file.
pub const ds41_weight_bytes: u64 = 103430000000;
pub const publisher_min_bytes: u64 = 115 * gib;

/// layout.zig fp8 rows, ratios 2, 2, 2, 1: 3 * (584+132)/2 + (584+132).
pub const fp8_bytes_per_token: u64 = 1790;
/// Same families with the fp4 comp row (384) and the fp8 index row.
pub const q4_bytes_per_token: u64 = 1290;
pub const native_window: u64 = 1 << 20;
pub const window_tokens: u64 = 128;
/// lecore-deepseek-v4-flash-hrr: the gateway's needle left vLLM 2090 tokens.
pub const spill_gpu_tokens: u64 = 2090;
/// Qwen2.5-0.5B-lecore-infmem delta2 state. Not a DeepSeek figure.
pub const infmem_measured_bytes: u64 = 8945664;

pub const Fit = struct {
    mode: Mode,
    experimental: bool,
    bytes_per_token: u64,
    tokens: u64,
    kv_bytes: u64,
    total_bytes: u64,
    fits_pool: bool,
    useful: bool,
};

pub fn bytesPerToken(mode: Mode) u64 {
    return switch (mode) {
        .q4 => q4_bytes_per_token,
        .infmem, .hrr => 0,
        else => fp8_bytes_per_token,
    };
}

pub fn tokenBudget(mode: Mode) u64 {
    return switch (mode) {
        .window => window_tokens,
        .spill => spill_gpu_tokens,
        .infmem, .hrr => 0,
        else => native_window,
    };
}

pub fn fit(mode: Mode) Fit {
    const tokens = tokenBudget(mode);
    const each = bytesPerToken(mode);
    const kv = tokens * each;
    const total = ds41_weight_bytes + kv;
    return .{
        .mode = mode,
        .experimental = mode.experimental(),
        .bytes_per_token = each,
        .tokens = tokens,
        .kv_bytes = kv,
        .total_bytes = total,
        .fits_pool = total <= strix_pool_bytes and !mode.experimental(),
        .useful = tokens >= 32768 and !mode.experimental(),
    };
}

pub fn residualBytes() u64 {
    return strix_pool_bytes - ds41_weight_bytes;
}

pub fn publisherShortfall() u64 {
    return publisher_min_bytes - strix_pool_bytes;
}

test "release fp8 and fp4 rows match the family layout" {
    const fp8_row: u64 = 584;
    const fp4_row: u64 = 384;
    const index_row: u64 = 132;
    const fp8 = 3 * (fp8_row + index_row) / 2 + (fp8_row + index_row);
    const fp4 = 3 * (fp4_row + index_row) / 2 + (fp4_row + index_row);
    try std.testing.expectEqual(fp8_bytes_per_token, fp8);
    try std.testing.expectEqual(q4_bytes_per_token, fp4);
    try std.testing.expectEqual(@as(u64, 1790), fp8);
    try std.testing.expectEqual(@as(u64, 1290), fp4);
}

test "DS4.1 weights fit the Strix pool and the published 115 GiB floor does not" {
    try std.testing.expect(ds41_weight_bytes < strix_pool_bytes);
    try std.testing.expect(publisher_min_bytes > strix_pool_bytes);
    try std.testing.expectEqual(@as(u64, 7655779205), publisherShortfall());
    const left = residualBytes();
    try std.testing.expect(left > 11 * gib);
    try std.testing.expect(left < 12 * gib);
}

test "fp8 and q4 hold the native window; window and spill fit and are not long context" {
    const fp8 = fit(.fp8);
    const exact = fit(.exact);
    const q8 = fit(.q8);
    const q4 = fit(.q4);
    try std.testing.expectEqual(fp8.kv_bytes, exact.kv_bytes);
    try std.testing.expectEqual(fp8.kv_bytes, q8.kv_bytes);
    try std.testing.expect(fp8.fits_pool and fp8.useful);
    try std.testing.expect(q4.fits_pool and q4.useful);
    try std.testing.expect(q4.kv_bytes < fp8.kv_bytes);
    const saved = fp8.kv_bytes - q4.kv_bytes;
    try std.testing.expect(saved < publisherShortfall());
    const window = fit(.window);
    const spill = fit(.spill);
    try std.testing.expect(window.fits_pool and !window.useful);
    try std.testing.expect(spill.fits_pool and !spill.useful);
    try std.testing.expectEqual(window_tokens, window.tokens);
    try std.testing.expectEqual(spill_gpu_tokens, spill.tokens);
}

test "infmem and hrr stay off the fit" {
    for ([_]Mode{ .infmem, .hrr }) |mode| {
        const row = fit(mode);
        try std.testing.expect(row.experimental);
        try std.testing.expect(!row.fits_pool);
        try std.testing.expect(!row.useful);
        try std.testing.expect(!mode.changesLiveCache());
    }
    try std.testing.expect(!Mode.exact.changesLiveCache());
}
