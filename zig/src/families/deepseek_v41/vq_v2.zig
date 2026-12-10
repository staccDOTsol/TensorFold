const std = @import("std");
pub const Err = error{ Truncated, BadMagic, UnsupportedVersion, InvalidGeometry, Overflow, MissingSlot, InvalidOffset, InvalidCode, InvalidRow };
fn get(comptime T: type, buf: []const u8, off: usize) Err!T {
    if (off > buf.len or buf.len - off < @sizeOf(T)) return error.Truncated;
    return std.mem.readInt(T, buf[off..][0..@sizeOf(T)], .little);
}
fn add(a: usize, b: usize) Err!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}
fn mul(a: usize, b: usize) Err!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

pub fn v2Offset(header: []const u8, total: usize, layer: u32, expert: usize, which: usize) Err!usize {
    if (try get(u32, header, 0) != 0x4c565144) return error.BadMagic;
    if (try get(u32, header, 4) != 2) return error.UnsupportedVersion;
    if (try get(u32, header, 8) != layer) return error.InvalidGeometry;
    const count = try get(u32, header, 12);
    if (count == 0 or count > 4096 or expert >= count or which >= 3) return error.InvalidGeometry;
    const end = 16 + @as(usize, count) * 24;
    if (header.len < end or total < end) return error.Truncated;
    const off = std.math.cast(usize, try get(u64, header, 16 + (expert * 3 + which) * 8)) orelse return error.InvalidOffset;
    if (off == 0) return error.MissingSlot;
    if (off < end or off >= total) return error.InvalidOffset;
    return off;
}

pub const Matrix = struct {
    dim: usize,
    nc: usize,
    rows: usize,
    cols: usize,
    width: usize,
    gains: usize,
    indices: usize,
    end: usize,
    pub fn parse(payload: []const u8) Err!Matrix {
        if (try get(u32, payload, 0) != 0x51565144) return error.BadMagic;
        const dim: usize = try get(u16, payload, 4);
        const nc: usize = try get(u16, payload, 6);
        const rows: usize = try get(u32, payload, 8);
        const cols: usize = try get(u32, payload, 12);
        if ((dim != 4 and dim != 8) or nc == 0 or rows == 0 or cols == 0 or cols % dim != 0) return error.InvalidGeometry;
        const width: usize = if (nc == 1) 1 else std.math.log2_int_ceil(usize, nc);
        const gains = try add(16, try mul(try mul(nc, dim), 2));
        const indices = try add(gains, try mul(rows, 2));
        const nbits = try mul(try mul(rows, cols / dim), width);
        const end = try add(indices, (try add(nbits, 7)) / 8);
        if (payload.len < end) return error.Truncated;
        return .{ .dim = dim, .nc = nc, .rows = rows, .cols = cols, .width = width, .gains = gains, .indices = indices, .end = end };
    }
    pub fn decodeRow(m: Matrix, payload: []const u8, row: usize, out: []f32) Err!void {
        if (row >= m.rows or out.len != m.cols) return error.InvalidRow;
        if (payload.len < m.end) return error.Truncated;
        const scale: f32 = @floatCast(@as(f16, @bitCast(try get(u16, payload, m.gains + row * 2))));
        for (0..m.cols / m.dim) |block| {
            const start = (row * (m.cols / m.dim) + block) * m.width;
            var code: usize = 0;
            for (0..m.width) |bit| {
                const p = start + bit;
                code |= @as(usize, (payload[m.indices + p / 8] >> @as(u3, @intCast(p % 8))) & 1) << @as(std.math.Log2Int(usize), @intCast(bit));
            }
            if (code >= m.nc) return error.InvalidCode;
            for (0..m.dim) |lane| {
                const half: f16 = @bitCast(try get(u16, payload, 16 + 2 * (code * m.dim + lane)));
                out[block * m.dim + lane] = @as(f32, @floatCast(half)) * scale;
            }
        }
    }
};

pub const Projection = enum { gate, up, down };
/// Return only the validated bytes of the expert matrix, never adjacent payloads or padding.
/// Backbone geometry and exact packing are checked before a HIP launcher can see the bytes.
pub fn backbonePayload(layer_blob: []const u8, layer: u32, expert: usize, which: Projection) Err![]const u8 {
    if (try get(u32, layer_blob, 12) != 384) return error.InvalidGeometry;
    const offset = try v2Offset(layer_blob, layer_blob.len, layer, expert, @backingInt(which));
    var end = layer_blob.len;
    for (0..384 * 3) |slot| {
        const other = try get(u64, layer_blob, 16 + slot * 8);
        if (other > offset and other < end) end = @intCast(other);
    }
    const payload = layer_blob[offset..end];
    const m = try Matrix.parse(payload);
    const down = which == .down;
    if (m.dim != 8 or m.nc != 2048 or m.rows != (if (down) @as(usize, 5120) else 2304) or
        m.cols != (if (down) @as(usize, 2304) else 5120)) return error.InvalidGeometry;
    return payload[0..m.end];
}

test "backbone payload rejects incomplete or wrong-shaped slots" {
    var b: [9232 + 43]u8 = undefined;
    @memset(&b, 0);
    std.mem.writeInt(u32, b[0..4], 0x4c565144, .little);
    std.mem.writeInt(u32, b[4..8], 2, .little);
    std.mem.writeInt(u32, b[12..16], 384, .little);
    std.mem.writeInt(u64, b[16..24], 9232, .little);
    try std.testing.expectError(error.BadMagic, backbonePayload(&b, 0, 0, .gate));
    try std.testing.expectError(error.MissingSlot, backbonePayload(&b, 0, 0, .up));
    try std.testing.expectError(error.Truncated, backbonePayload(b[0..9200], 0, 0, .gate));
    @memcpy(b[9232..9248], "DQVQ\x04\x00\x03\x00\x01\x00\x00\x00\x04\x00\x00\x00");
    try std.testing.expectError(error.InvalidGeometry, backbonePayload(&b, 0, 0, .gate));
}

pub const Window = struct { offset: usize, bytes: usize };
pub const ExpertRead = struct { id: u16, windows: [3]Window };

/// Build the file-read plan for one token. Only the 18 chosen VQ projections need to
/// be resident. The complete GGUF tensor length and its currently readable prefix
/// are separate; a valid offset in the header is not proof its matrix is available.
pub fn backboneReadPlan(header: []const u8, total: usize, available: usize, layer: u32, picks: [6]u16) Err![6]ExpertRead {
    const slots = 384 * 3;
    const header_len = 16 + slots * 8;
    if (header.len < header_len or total < header_len or available < header_len) return error.Truncated;
    if (try get(u32, header, 0) != 0x4c565144) return error.BadMagic;
    if (try get(u32, header, 4) != 2) return error.UnsupportedVersion;
    if (try get(u32, header, 8) != layer or try get(u32, header, 12) != 384)
        return error.InvalidGeometry;
    var offsets: [slots + 1]usize = undefined;
    for (0..slots) |slot| {
        const n = std.math.cast(usize, try get(u64, header, 16 + slot * 8)) orelse return error.InvalidOffset;
        if (n < header_len or n >= total) return error.InvalidOffset;
        if (slot != 0 and n <= offsets[slot - 1]) return error.InvalidOffset;
        offsets[slot] = n;
    }
    offsets[slots] = total;
    var out: [6]ExpertRead = undefined;
    for (picks, 0..) |expert, i| {
        if (expert >= 384 or std.mem.indexOfScalar(u16, picks[0..i], expert) != null) return error.InvalidGeometry;
        out[i].id = expert;
        for (0..3) |j| {
            const slot = @as(usize, expert) * 3 + j;
            const rows: usize = if (j == 2) 5120 else 2304;
            const cols: usize = if (j == 2) 2304 else 5120;
            const sz = 32784 + 2 * rows + rows * (cols / 8) * 11 / 8;
            const end = try add(offsets[slot], sz);
            if (end > offsets[slot + 1]) return error.InvalidOffset;
            if (end > available) return error.Truncated;
            out[i].windows[j] = .{ .offset = offsets[slot], .bytes = sz };
        }
    }
    return out;
}

test "sparse expert plan preserves router order and rejects unavailable or malformed windows" {
    const count = 384 * 3;
    const hlen = 16 + count * 8;
    const stride = 2_100_000;
    const total = hlen + stride * count;
    var b: [hlen]u8 = @splat(0);
    std.mem.writeInt(u32, b[0..4], 0x4c565144, .little);
    std.mem.writeInt(u32, b[4..8], 2, .little);
    std.mem.writeInt(u32, b[12..16], 384, .little);
    for (0..count) |slot| std.mem.writeInt(u64, b[16 + slot * 8 ..][0..8], hlen + stride * slot, .little);
    const picks = [6]u16{ 79, 4, 102, 27, 44, 16 };
    const p = try backboneReadPlan(&b, total, hlen + stride * 310, 0, picks);
    for (p, picks) |row, id| {
        try std.testing.expectEqual(id, row.id);
        try std.testing.expectEqual(hlen + stride * 3 * @as(usize, id), row.windows[0].offset);
        try std.testing.expectEqual(@as(usize, 2_064_912), row.windows[0].bytes);
    }
    try std.testing.expectError(error.Truncated, backboneReadPlan(&b, total, hlen + 9, 0, picks));
    try std.testing.expectError(error.InvalidGeometry, backboneReadPlan(&b, total, total, 0, .{ 79, 79, 102, 27, 44, 16 }));
    try std.testing.expectError(error.InvalidGeometry, backboneReadPlan(&b, total, total, 0, .{ 384, 4, 102, 27, 44, 16 }));
    std.mem.writeInt(u64, b[16 + 13 * 8 ..][0..8], hlen + stride * 12 + 128, .little);
    try std.testing.expectError(error.InvalidOffset, backboneReadPlan(&b, total, total, 0, picks));
}
