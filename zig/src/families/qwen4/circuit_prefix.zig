//! Prepended circuit layers for the Qwen4 forward. This file stays inside the Qwen4 module.

const std = @import("std");

const port_base: u32 = 2_000_000;
const circuit_base: u32 = port_base + 4 * 256;
const layer_magic = "QCLAY1\x00";

const Words = struct { iv: [8]u32, k: [64]u32 };

pub fn pull(a: std.mem.Allocator, tokens: []const u32, layers: []const u8) !?[32]u8 {
    return hash(a, tokens, layers) catch |err| switch (err) {
        error.NotGated => return null,
        else => return err,
    };
}

pub fn onlyPorts(tokens: []const u32) bool {
    if (tokens.len == 0) return false;
    for (tokens) |token| {
        if (token < port_base or token >= circuit_base + 256) return false;
    }
    return true;
}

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

fn hashWords(words: Words, data: []const u8) [32]u8 {
    var state = words.iv;
    var block: [64]u8 = undefined;
    var offset: usize = 0;
    const bit_len: u64 = data.len * 8;
    while (offset + 64 <= data.len) : (offset += 64) compress(&state, words.k, data[offset..][0..64]);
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

fn message(a: std.mem.Allocator, tokens: []const u32) !?[]u8 {
    var tools: std.ArrayList(u8) = .empty;
    var chain: std.ArrayList(u8) = .empty;
    defer tools.deinit(a);
    defer chain.deinit(a);
    var gated = false;
    for (tokens) |token| {
        if (token >= circuit_base and token < circuit_base + 256) gated = true;
        if (token < port_base or token >= circuit_base) continue;
        const offset = token - port_base;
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

fn hash(a: std.mem.Allocator, tokens: []const u32, layers: []const u8) ![32]u8 {
    const text = (try message(a, tokens)) orelse return error.NotGated;
    defer a.free(text);
    return hashWords(try unpackLayers(layers), text);
}

fn fill(buf: []u8, byte: u8) []const u8 {
    @memset(buf, byte);
    return buf;
}

test "the Qwen4 forward prefix hashes prepended layers before the vocab gate" {
    const a = std.testing.allocator;
    const blob = @embedFile("fixtures/qwen4-circuit-layers.bin");
    var a55: [55]u8 = undefined;
    var b56: [56]u8 = undefined;
    var c64: [64]u8 = undefined;
    var d120: [120]u8 = undefined;
    const samples = [_][]const u8{
        "",             "a",      "abc",    "hello", "0123456789",                       fill(&a55, 'a'), fill(&b56, 'b'), fill(&c64, 'c'), fill(&d120, 'd'),
        "\x00\x01\x02", "sha256", "port-3", "qwen4", "0123456789abcdef0123456789abcdef", "fff",
    };
    try std.testing.expectEqual(@as(usize, 15), samples.len);
    for (samples) |text| {
        const ids = try a.alloc(u32, text.len + 1);
        defer a.free(ids);
        ids[0] = circuit_base + 2;
        for (text, 0..) |byte, i| ids[i + 1] = port_base + 3 * 256 + byte;
        const got = (try pull(a, ids, blob)).?;
        var expect: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &expect, .{});
        try std.testing.expectEqualSlices(u8, &expect, &got);
        try std.testing.expect(onlyPorts(ids));
    }
}
