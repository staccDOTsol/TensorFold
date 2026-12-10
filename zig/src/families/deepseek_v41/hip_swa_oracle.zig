//! CPU oracle for the DS4.1 512-wide SWA decode subgraph.
//! Query and cached shared K/V rows must already be RoPE'd and dequantized.
//! No compressed rows, GPU bit parity, or inference-server integration is implied.
const std = @import("std");

pub const width = 512;
pub const window = 128;
pub const ring_rows = 256;
pub const prefix = 448;
pub const Row = [width]f32;
pub const Rotary = [64]f32; // first 32 cosine, second 32 sine.

pub fn firstVisible(pos: usize) usize {
    return pos -| (window - 1);
}

pub fn rotateTail(row: *Row, table: Rotary, inverse: bool) void {
    for (0..32) |i| {
        const j = prefix + 2 * i;
        const a = row[j];
        const b = row[j + 1];
        const c = table[i];
        const s = if (inverse) -table[32 + i] else table[32 + i];
        row[j] = a * c - b * s;
        row[j + 1] = a * s + b * c;
    }
}

// The sink contributes denominator mass but no value. Use an online maximum
// starting at the sink, so arbitrary finite score shifts do not overflow exp.
pub fn decode(query: *const Row, cache: []const Row, pos: usize, sink: f32, table: Rotary) error{ InvalidRingLength, NonFinite }!Row {
    if (cache.len != ring_rows) return error.InvalidRingLength;
    if (!std.math.isFinite(sink)) return error.NonFinite;
    var out: Row = @splat(0);
    var max = sink;
    var mass: f32 = 1;
    for (0..pos - firstVisible(pos) + 1) |i| {
        const key = &cache[(firstVisible(pos) + i) % ring_rows];
        var score: f32 = 0;
        for (query, key) |q, k| score += q * k;
        score /= @sqrt(@as(f32, width));
        if (!std.math.isFinite(score)) return error.NonFinite;
        const next = @max(max, score);
        const carry = @exp(max - next);
        const weight = @exp(score - next);
        mass = mass * carry + weight;
        for (&out, key) |*v, k| v.* = v.* * carry + weight * k;
        max = next;
    }
    for (&out) |*v| v.* /= mass;
    rotateTail(&out, table, true);
    return out;
}

fn unitRotary() Rotary {
    var t: Rotary = @splat(0);
    @memset(t[0..32], 1);
    return t;
}

test "SWA includes the current token, removes exactly one old token, and wraps the physical ring" {
    var cache: [ring_rows]Row = @splat(@splat(0));
    cache[0][0] = 128;
    cache[1][0] = 64;
    cache[255][0] = 256;
    const q: Row = @splat(0);
    try std.testing.expectEqual(@as(usize, 0), firstVisible(127));
    try std.testing.expectEqual(@as(usize, 1), firstVisible(128));
    try std.testing.expectEqual(@as(usize, 2), firstVisible(129));
    for ([_]usize{ 127, 128, 129, 255, 256 }, [_]f32{ 192, 64, 0, 256, 384 }) |pos, numerator| {
        const y = try decode(&q, &cache, pos, 0, unitRotary());
        try std.testing.expectApproxEqAbs(numerator / 129, y[0], 0.00001);
    }
}

test "SWA final inverse RoPE rotates only adjacent tail pairs and sink adds no value" {
    var cache: [ring_rows]Row = @splat(@splat(0));
    cache[0][447] = 6;
    cache[0][448] = 4;
    cache[0][449] = 10;
    var table: Rotary = @splat(0);
    table[32] = 1;
    const q: Row = @splat(0);
    const y = try decode(&q, &cache, 0, 0, table);
    try std.testing.expectEqual(@as(f32, 3), y[447]);
    try std.testing.expectEqual(@as(f32, 5), y[448]);
    try std.testing.expectEqual(@as(f32, -2), y[449]);
    var x = y;
    rotateTail(&x, table, false);
    try std.testing.expectEqual(@as(f32, 2), x[448]);
    try std.testing.expectEqual(@as(f32, 5), x[449]);
}

test "SWA dominant sink and dominant key remain finite without masking invalid scores" {
    var cache: [ring_rows]Row = @splat(@splat(0));
    cache[0][0] = 10000;
    var q: Row = @splat(0);
    q[0] = 10000;
    const y = try decode(&q, &cache, 0, -10000, unitRotary());
    try std.testing.expectEqual(@as(f32, 10000), y[0]);
    try std.testing.expectEqual(@as(f32, 0), (try decode(&q, &cache, 0, 10000000, unitRotary()))[0]);
    try std.testing.expectError(error.InvalidRingLength, decode(&q, cache[0..3], 0, 0, unitRotary()));
    q[0] = std.math.inf(f32);
    try std.testing.expectError(error.NonFinite, decode(&q, &cache, 0, 0, unitRotary()));
}
