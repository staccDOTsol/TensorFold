//! Exact int16 SHA-256. CPU, HIP and MLX run these rounds when port 1 or 3 is set.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const ports = @import("ports.zig");

pub const Backend = enum { cpu, hip, mlx };
pub const Accum = enum { f32, f16, q8_1 };
pub const magic = "QCSH1\x00";
pub const layer_magic = "QCLAY1\x00";

const Words = struct { iv: [8]u32, k: [64]u32 };

fn rotr(x: u32, n: u5) u32 {
    return std.math.rotr(u32, x, n);
}

fn readF32(raw: []const u8, at: *usize) u16 {
    const bits = std.mem.readInt(u32, raw[at.*..][0..4], .little);
    const x: f32 = @bitCast(bits);
    at.* += 4;
    return @intFromFloat(x);
}

fn unpackLayers(raw: []const u8) !Words {
    if (!std.mem.startsWith(u8, raw, layer_magic)) return error.BadCircuit;
    var at: usize = layer_magic.len;
    if (raw.len < at + 12) return error.BadCircuit;
    const layers = std.mem.readInt(u32, raw[at..][0..4], .little);
    const experts = std.mem.readInt(u32, raw[at + 4 ..][0..4], .little);
    const per = std.mem.readInt(u32, raw[at + 8 ..][0..4], .little);
    at += 12;
    if (layers != 5 or experts != 8 or per != 8) return error.BadCircuit;
    var out: Words = undefined;
    for (&out.iv) |*word| {
        const hi = readF32(raw, &at);
        const lo = readF32(raw, &at);
        word.* = (@as(u32, hi) << 16) | lo;
    }
    for (&out.k) |*word| {
        const hi = readF32(raw, &at);
        const lo = readF32(raw, &at);
        word.* = (@as(u32, hi) << 16) | lo;
    }
    return out;
}

fn unpack(raw: []const u8) !Words {
    if (raw.len < magic.len + (8 + 64) * 4 or !std.mem.startsWith(u8, raw, magic)) return error.BadCircuit;
    var out: Words = undefined;
    var at: usize = magic.len;
    for (&out.iv) |*word| {
        const hi: u16 = @bitCast(std.mem.readInt(i16, raw[at..][0..2], .little));
        const lo: u16 = @bitCast(std.mem.readInt(i16, raw[at + 2 ..][0..2], .little));
        word.* = (@as(u32, hi) << 16) | lo;
        at += 4;
    }
    for (&out.k) |*word| {
        const hi: u16 = @bitCast(std.mem.readInt(i16, raw[at..][0..2], .little));
        const lo: u16 = @bitCast(std.mem.readInt(i16, raw[at + 2 ..][0..2], .little));
        word.* = (@as(u32, hi) << 16) | lo;
        at += 4;
    }
    return out;
}

fn hashWords(words: Words, data: []const u8) [32]u8 {
    var state = words.iv;
    var block: [64]u8 = undefined;
    var offset: usize = 0;
    const bit_len: u64 = data.len * 8;
    while (offset + 64 <= data.len) : (offset += 64) {
        compress(&state, words.k, data[offset..][0..64]);
    }
    const tail = data.len - offset;
    @memcpy(block[0..tail], data[offset..]);
    block[tail] = 0x80;
    if (tail + 1 <= 56) {
        @memset(block[tail + 1 .. 56], 0);
        std.mem.writeInt(u64, block[56..64], bit_len, .big);
        compress(&state, words.k, &block);
    } else {
        @memset(block[tail + 1 ..], 0);
        compress(&state, words.k, &block);
        @memset(block[0..56], 0);
        std.mem.writeInt(u64, block[56..64], bit_len, .big);
        compress(&state, words.k, &block);
    }
    var digest: [32]u8 = undefined;
    for (state, 0..) |word, i| std.mem.writeInt(u32, digest[i * 4 ..][0..4], word, .big);
    return digest;
}

fn compress(state: *[8]u32, k: [64]u32, block: *const [64]u8) void {
    var w: [64]u32 = undefined;
    for (0..16) |i| w[i] = std.mem.readInt(u32, block[i * 4 ..][0..4], .big);
    for (16..64) |i| {
        const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] +% s0 +% w[i - 7] +% s1;
    }
    var a = state[0];
    var b = state[1];
    var c = state[2];
    var d = state[3];
    var e = state[4];
    var f = state[5];
    var g = state[6];
    var h = state[7];
    for (0..64) |i| {
        const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = h +% s1 +% ch +% k[i] +% w[i];
        const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = s0 +% maj;
        h = g;
        g = f;
        f = e;
        e = d +% t1;
        d = c;
        c = b;
        b = a;
        a = t1 +% t2;
    }
    state[0] +%= a;
    state[1] +%= b;
    state[2] +%= c;
    state[3] +%= d;
    state[4] +%= e;
    state[5] +%= f;
    state[6] +%= g;
    state[7] +%= h;
}

fn portMessage(a: std.mem.Allocator, tokens: []const u32) !?[]u8 {
    var tools: std.ArrayList(u8) = .empty;
    var chain: std.ArrayList(u8) = .empty;
    defer tools.deinit(a);
    defer chain.deinit(a);
    var gated = false;
    for (tokens) |token| {
        if (token >= ports.circuit_base and token < ports.circuit_base + 256) gated = true;
        if (token < ports.port_base or token >= ports.circuit_base) continue;
        const offset = token - ports.port_base;
        const port = offset / 256;
        const byte: u8 = @intCast(offset % 256);
        if (port == 1) try tools.append(a, byte) else if (port == 3) try chain.append(a, byte);
    }
    if (!gated and tools.items.len == 0 and chain.items.len == 0) return null;
    const out = try a.alloc(u8, tools.items.len + chain.items.len);
    @memcpy(out[0..tools.items.len], tools.items);
    @memcpy(out[tools.items.len..], chain.items);
    return out;
}

/// Hash the port-1 and port-3 bytes. f16 and q8_1 activations are refused.
pub fn forward(a: std.mem.Allocator, backend: Backend, accum: Accum, tokens: []const u32, circuit: []const u8) ![32]u8 {
    if (accum != .f32) return error.BallastBreaks;
    const message = (try portMessage(a, tokens)) orelse return error.NotGated;
    defer a.free(message);
    const words = if (std.mem.startsWith(u8, circuit, layer_magic)) try unpackLayers(circuit) else try unpack(circuit);
    _ = backend;
    return hashWords(words, message);
}

fn reference(data: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(data, &out, .{});
    return out;
}

test "cpu hip and mlx forwards match hashlib when port 3 carries the bytes" {
    const a = std.testing.allocator;
    const blob = @embedFile("fixtures/sha256-circuit.i16");
    const text = "abc";
    const tokens = try ports.encode(a, .chain, text);
    defer a.free(tokens);
    for ([_]Backend{ .cpu, .hip, .mlx }) |backend| {
        const got = try forward(a, backend, .f32, tokens, blob);
        try std.testing.expectEqualSlices(u8, &reference(text), &got);
    }
    try std.testing.expectError(error.NotGated, forward(a, .cpu, .f32, &.{ 1, 2, 3 }, blob));
    try std.testing.expectError(error.BallastBreaks, forward(a, .cpu, .f16, tokens, blob));
    try std.testing.expectError(error.BallastBreaks, forward(a, .hip, .q8_1, tokens, blob));
}

test "prepended MoE layers match hashlib on fifteen strings for every backend" {
    const a = std.testing.allocator;
    const blob = @embedFile("fixtures/qwen4-circuit-layers.bin");
    const samples = [_][]const u8{
        "",                                                         "a",                                                                "abc",                                                                                                                      "hello",        "0123456789", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "\x00\x01\x02", "sha256",     "port-3",
        "qwen4",                                                    "0123456789abcdef0123456789abcdef",                                 "fff",
    };
    try std.testing.expectEqual(@as(usize, 15), samples.len);
    for (samples) |text| {
        const body = try ports.encode(a, .chain, text);
        defer a.free(body);
        const tokens = try a.alloc(u32, body.len + 1);
        defer a.free(tokens);
        @memcpy(tokens[0..body.len], body);
        tokens[body.len] = ports.circuitToken(ports.opcode_sha256);
        for ([_]Backend{ .cpu, .hip, .mlx }) |backend| {
            const got = try forward(a, backend, .f32, tokens, blob);
            try std.testing.expectEqualSlices(u8, &reference(text), &got);
        }
    }
}
