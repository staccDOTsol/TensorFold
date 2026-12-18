//! Lecore DQVL expert blobs. v2 keeps a per-matrix f16 codebook; v3 shares E4M3 and reads mnb from the payload.
const std = @import("std");

pub const magic_blob: u32 = 0x4C565144;
pub const magic_v2: u32 = 0x51565144;
pub const magic_v3: u32 = 0x33565144;
pub const dim: usize = 8;

pub const Which = enum(u8) { gate = 0, up = 1, down = 2 };

pub const Error = error{
    TooShort,
    BadBlobMagic,
    BadVersion,
    BadNexp,
    NoMatrix,
    BadPayloadMagic,
    BadShape,
    BadDim,
    BadFlags,
    Truncated,
};

pub const Summary = struct { version: u32, layer: u32, experts: u32, codewords: u32, bits: u8, mnb: u8 };

pub fn halfToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

/// E4M3FN. 0x7F and 0xFF are NaN, and a zero exponent is `mantissa * 2^-9`.
pub fn e4m3(code: u8) f32 {
    const abs: u8 = code & 0x7f;
    const sign = code & 0x80 != 0;
    if (abs == 0) return if (sign) -0.0 else 0;
    if (abs == 0x7f) return std.math.nan(f32);
    const exp: i32 = @intCast((code >> 3) & 0x0f);
    const man: i32 = @intCast(code & 0x07);
    const value: f32 = if (exp == 0) @as(f32, @floatFromInt(man)) * 0x1p-9 else (1 + @as(f32, @floatFromInt(man)) / 8) * @exp2(@as(f32, @floatFromInt(exp - 7)));
    return if (sign) -value else value;
}

fn u16at(b: []const u8, at: usize) u16 {
    return std.mem.readInt(u16, b[at..][0..2], .little);
}
fn u32at(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}
fn u64at(b: []const u8, at: usize) u64 {
    return std.mem.readInt(u64, b[at..][0..8], .little);
}

fn nbits(nc: u32) u32 {
    var n: u32 = 0;
    while ((@as(u32, 1) << @intCast(n)) < nc) n += 1;
    return if (n < 1) 1 else n;
}

/// Magic, version 2 or 3, and a slot table that fits.
pub fn check(blob: []const u8) Error!Summary {
    if (blob.len < 16) return error.TooShort;
    if (u32at(blob, 0) != magic_blob) return error.BadBlobMagic;
    const ver = u32at(blob, 4);
    if (ver < 2 or ver > 3) return error.BadVersion;
    const experts = u32at(blob, 12);
    if (experts < 1 or experts > 4096) return error.BadNexp;
    if (blob.len < 16 + @as(usize, experts) * 3 * 8) return error.Truncated;
    return .{ .version = ver, .layer = u32at(blob, 8), .experts = experts, .codewords = 0, .bits = 0, .mnb = 0 };
}

pub fn slot(blob: []const u8, expert: usize, which: Which) Error!u64 {
    const head = try check(blob);
    if (expert >= head.experts) return error.BadNexp;
    return u64at(blob, 16 + (expert * 3 + @backingInt(which)) * 8);
}

const Opened = struct {
    codebook: []const u8,
    gains: []const u8,
    stream: []const u8,
    plane: ?[]const u8,
    v3: bool,
    nc: u32,
    nbit: u32,
    mnb: u32,
    rows: u32,
    cols: u32,
};

fn openAt(blob: []const u8, off: usize, rows: u32, cols: u32) Error!Opened {
    if (off + 16 > blob.len) return error.Truncated;
    const pay = blob[off..];
    const magic = u32at(pay, 0);
    const v3 = switch (magic) {
        magic_v2 => false,
        magic_v3 => true,
        else => return error.BadPayloadMagic,
    };
    const width = u16at(pay, 4);
    const nc: u32 = u16at(pay, 6);
    if (u32at(pay, 8) != rows or u32at(pay, 12) != cols) return error.BadShape;
    if (width != dim or cols % dim != 0 or rows == 0) return error.BadDim;
    const bits = nbits(nc);
    const groups: usize = cols / dim;
    var out = Opened{ .codebook = &.{}, .gains = &.{}, .stream = &.{}, .plane = null, .v3 = v3, .nc = nc, .nbit = bits, .mnb = bits, .rows = rows, .cols = cols };
    if (!v3) {
        const cb = nc * dim * 2;
        if (pay.len < 16 + cb + rows * 2) return error.Truncated;
        out.codebook = pay[16..][0..cb];
        out.gains = pay[16 + cb ..][0 .. rows * 2];
        out.stream = pay[16 + cb + rows * 2 ..];
        const total = @as(usize, rows) * groups;
        const need: usize = if (bits == 8) total else ((total - 1) * bits >> 3) + 3;
        if (out.stream.len < need) return error.Truncated;
        return out;
    }
    if (pay.len < 32) return error.Truncated;
    const flags = u32at(pay, 16);
    const mnb = u32at(pay, 20);
    const cb_off: usize = @intCast(u64at(pay, 24));
    if (flags & 1 == 0 or mnb < 1 or mnb > 16) return error.BadFlags;
    const plane = flags & 2 != 0;
    if (plane != (bits > mnb)) return error.BadFlags;
    const cb_len = @as(usize, nc) * dim;
    if (cb_off + cb_len > blob.len) return error.Truncated;
    out.codebook = blob[cb_off..][0..cb_len];
    out.mnb = mnb;
    if (pay.len < 32 + rows * 2) return error.Truncated;
    out.gains = pay[32..][0 .. rows * 2];
    out.stream = pay[32 + rows * 2 ..];
    const mrow = (groups * mnb + 7) / 8;
    const main = @as(usize, rows) * mrow;
    const last = @as(usize, rows - 1) * mrow + (((groups - 1) * mnb) >> 3) + 3;
    if (out.stream.len < @max(main, last)) return error.Truncated;
    if (plane) {
        const prow = (groups + 7) / 8;
        const plane_len = @as(usize, rows) * prow;
        if (out.stream.len < main + plane_len) return error.Truncated;
        out.plane = out.stream[main..][0..plane_len];
    }
    return out;
}

fn word(m: Opened, idx: u32) [dim]f32 {
    var c: [dim]f32 = undefined;
    if (m.v3) {
        for (0..dim) |d| c[d] = e4m3(m.codebook[@as(usize, idx) * dim + d]);
    } else {
        for (0..dim) |d| c[d] = halfToF32(u16at(m.codebook, @as(usize, idx) * dim * 2 + d * 2));
    }
    return c;
}

fn indexAt(m: Opened, row: usize, group: usize) u32 {
    const groups = m.cols / dim;
    if (!m.v3) {
        const gi = row * groups + group;
        if (m.nbit == 8) return m.stream[gi];
        const bit = gi * m.nbit;
        const at = bit >> 3;
        const w = @as(u32, m.stream[at]) | (@as(u32, m.stream[at + 1]) << 8) | (@as(u32, m.stream[at + 2]) << 16);
        const mask = if (m.nbit >= 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(m.nbit)) - 1;
        return (w >> @intCast(bit & 7)) & mask;
    }
    const mrow = (groups * m.mnb + 7) / 8;
    const row_stream = m.stream[row * mrow ..];
    const bit = group * m.mnb;
    const at = bit >> 3;
    const w = @as(u32, row_stream[at]) | (@as(u32, row_stream[at + 1]) << 8) | (@as(u32, row_stream[at + 2]) << 16);
    var v = (w >> @intCast(bit & 7)) & ((@as(u32, 1) << @intCast(m.mnb)) - 1);
    if (m.plane) |plane| {
        const prow = (groups + 7) / 8;
        const byte = plane[row * prow + (group >> 3)];
        v |= @as(u32, (byte >> @intCast(group & 7)) & 1) << @intCast(m.mnb);
    }
    return v;
}

/// `out[row * cols + 8 * group + d] = codebook[index][d] * gain[row]`.
pub fn dequant(blob: []const u8, expert: usize, which: Which, rows: u32, cols: u32, out: []f32) Error!Summary {
    var head = try check(blob);
    const off = try slot(blob, expert, which);
    if (off == 0) return error.NoMatrix;
    if (out.len != @as(usize, rows) * cols) return error.BadShape;
    const m = try openAt(blob, @intCast(off), rows, cols);
    const groups = cols / dim;
    for (0..rows) |r| {
        const gain = halfToF32(u16at(m.gains, r * 2));
        for (0..groups) |g| {
            const c = word(m, indexAt(m, r, g));
            for (0..dim) |d| out[r * cols + g * dim + d] = c[d] * gain;
        }
    }
    head.codewords = m.nc;
    head.bits = @intCast(m.nbit);
    head.mnb = @intCast(m.mnb);
    return head;
}

/// The first present matrix's codebook size and index width, without writing weights.
pub fn summarize(blob: []const u8) Error!Summary {
    var head = try check(blob);
    var e: usize = 0;
    while (e < head.experts) : (e += 1) {
        for (0..3) |w| {
            const off = try slot(blob, e, @fromBackingInt(@intCast(w)));
            if (off == 0) continue;
            if (@as(usize, @intCast(off)) + 16 > blob.len) return error.Truncated;
            const pay = blob[@intCast(off)..];
            const magic = u32at(pay, 0);
            if (magic != magic_v2 and magic != magic_v3) return error.BadPayloadMagic;
            const width = u16at(pay, 4);
            if (width != dim) return error.BadDim;
            const nc = u16at(pay, 6);
            const bits = nbits(nc);
            const mnb: u32 = if (magic == magic_v3) u32at(pay, 20) else bits;
            if (magic == magic_v3 and (mnb < 1 or mnb > 16 or u32at(pay, 16) & 1 == 0)) return error.BadFlags;
            head.codewords = nc;
            head.bits = @intCast(bits);
            head.mnb = @intCast(mnb);
            return head;
        }
    }
    return error.NoMatrix;
}

fn put(b: *std.ArrayList(u8), a: std.mem.Allocator, bytes: []const u8) !void {
    try b.appendSlice(a, bytes);
}
fn putU(b: *std.ArrayList(u8), a: std.mem.Allocator, comptime T: type, v: T) !void {
    var tmp: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &tmp, v, .little);
    try put(b, a, &tmp);
}

test "v2 11-bit stream reconstructs codebook times the row gain" {
    const a = std.testing.allocator;
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(a);
    try putU(&b, a, u32, magic_blob);
    try putU(&b, a, u32, 2);
    try putU(&b, a, u32, 7);
    try putU(&b, a, u32, 1);
    const slot_at = b.items.len;
    try putU(&b, a, u64, 0);
    try putU(&b, a, u64, 0);
    try putU(&b, a, u64, 0);
    const pay = b.items.len;
    std.mem.writeInt(u64, b.items[slot_at..][0..8], pay, .little);
    try putU(&b, a, u32, magic_v2);
    try putU(&b, a, u16, 8);
    try putU(&b, a, u16, 2048);
    try putU(&b, a, u32, 1);
    try putU(&b, a, u32, 8);
    for (0..2048 * 8) |i| try putU(&b, a, u16, if (i == 17 * 8 + 3) 0x3c00 else 0);
    try putU(&b, a, u16, 0x4000);
    var bits: u32 = 17;
    var acc: u32 = 0;
    var n: u32 = 0;
    while (n < 11) : (n += 1) {
        acc |= (bits & 1) << @intCast(n);
        bits >>= 1;
    }
    try putU(&b, a, u16, @intCast(acc));
    try putU(&b, a, u8, 0);
    var out: [8]f32 = undefined;
    const got = try dequant(b.items, 0, .gate, 1, 8, &out);
    try std.testing.expectEqual(@as(u32, 2048), got.codewords);
    try std.testing.expectEqual(@as(u8, 11), got.bits);
    try std.testing.expectEqual(@as(f32, 2), out[3]);
    try std.testing.expectEqual(@as(f32, 0), out[0]);
}

test "v3 reads mnb 10 and mnb 12 from the payload, with one shared E4M3 codebook" {
    const a = std.testing.allocator;
    for ([_]u32{ 10, 12 }) |mnb| {
        const nc: u16 = if (mnb == 10) 1024 else 4096;
        const idx: u32 = if (mnb == 10) 1000 else 4000;
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        try putU(&b, a, u32, magic_blob);
        try putU(&b, a, u32, 3);
        try putU(&b, a, u32, 14);
        try putU(&b, a, u32, 1);
        const slot_at = b.items.len;
        try putU(&b, a, u64, 0);
        try putU(&b, a, u64, 0);
        try putU(&b, a, u64, 0);
        const cb = b.items.len;
        for (0..@as(usize, nc) * 8) |i| try putU(&b, a, u8, if (i == @as(usize, idx) * 8) 0x38 else 0);
        const pay = b.items.len;
        std.mem.writeInt(u64, b.items[slot_at + 8 ..][0..8], pay, .little);
        try putU(&b, a, u32, magic_v3);
        try putU(&b, a, u16, 8);
        try putU(&b, a, u16, nc);
        try putU(&b, a, u32, 1);
        try putU(&b, a, u32, 8);
        try putU(&b, a, u32, 1);
        try putU(&b, a, u32, mnb);
        try putU(&b, a, u64, cb);
        try putU(&b, a, u16, 0x3c00);
        try putU(&b, a, u16, @intCast(idx & 0xffff));
        try putU(&b, a, u8, @intCast(idx >> 16));
        var out: [8]f32 = undefined;
        const got = try dequant(b.items, 0, .up, 1, 8, &out);
        try std.testing.expectEqual(mnb, @as(u32, got.mnb));
        try std.testing.expectEqual(@as(f32, 1), out[0]);
        try std.testing.expectEqual(@as(f32, 0), out[1]);
    }
}

test "a short blob and a foreign magic are refused" {
    try std.testing.expectError(error.TooShort, check(&.{ 1, 2, 3 }));
    var bad: [16]u8 = @splat(0);
    try std.testing.expectError(error.BadBlobMagic, check(&bad));
    std.mem.writeInt(u32, bad[0..4], magic_blob, .little);
    std.mem.writeInt(u32, bad[4..8], 9, .little);
    try std.testing.expectError(error.BadVersion, check(&bad));
}
