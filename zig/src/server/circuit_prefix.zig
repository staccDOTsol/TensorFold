//! Prepended circuit layers run at the start of a language-model forward, before the vocab gate.

const std = @import("std");
const ports = @import("ports.zig");
const circuit_sha = @import("circuit_sha.zig");

pub fn pull(a: std.mem.Allocator, tokens: []const u32, layers: []const u8) !?[32]u8 {
    return circuit_sha.forward(a, .cpu, .f32, tokens, layers) catch |err| switch (err) {
        error.NotGated => return null,
        else => return err,
    };
}

pub fn onlyPorts(tokens: []const u32) bool {
    if (tokens.len == 0) return false;
    for (tokens) |token| {
        if (token < ports.port_base or token >= ports.circuit_base + 256) return false;
    }
    return true;
}

fn fill(buf: []u8, byte: u8) []const u8 {
    @memset(buf, byte);
    return buf;
}

test "a language-model prefix hashes prepended layers before the vocab gate" {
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
        const body = try ports.encode(a, .chain, text);
        defer a.free(body);
        const ids = try a.alloc(u32, body.len + 1);
        defer a.free(ids);
        ids[0] = ports.circuit_base + 2;
        @memcpy(ids[1..], body);
        const got = (try pull(a, ids, blob)).?;
        var expect: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &expect, .{});
        try std.testing.expectEqualSlices(u8, &expect, &got);
        try std.testing.expect(onlyPorts(ids));
    }
}
