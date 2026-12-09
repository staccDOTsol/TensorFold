//! Byte ports on a reserved token range. 0 user, 1 tools, 2 peer models, 3 chain.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const port_count: u8 = 4;
pub const port_base: u32 = 2_000_000;
pub const circuit_base: u32 = port_base + @as(u32, port_count) * 256;

pub const Port = enum(u8) { user = 0, tools = 1, peer = 2, chain = 3 };

pub const opcode_identity: u8 = 1;
pub const opcode_sha256: u8 = 2;

pub const template_fragment =
    \\{# user 0, tools 1, peer 2, chain 3 #}
    \\{% set ports = {"user":0,"tool":1,"tools":1,"peer":2,"chain":3} %}
;

pub fn tokenId(port: Port, byte: u8) u32 {
    return port_base + @as(u32, @backingInt(port)) * 256 + byte;
}

pub fn circuitToken(opcode: u8) u32 {
    return circuit_base + opcode;
}

pub fn addedTokenName(port: Port, byte: u8) [9]u8 {
    const hex = "0123456789abcdef";
    return .{ '<', '|', 'p', '0' + @backingInt(port), '_', hex[byte >> 4], hex[byte & 0xf], '|', '>' };
}

const Trace = struct {
    opcode: u8,
    port: Port,
    input_len: u32,
    output_len: u32,
};

pub const Router = struct {
    ports: [port_count]std.ArrayList(u8),
    traces: std.ArrayList(Trace),
    trace_body: std.ArrayList(u8),
    /// Set from the checkpoint manifest. The hash covers it.
    mode: @import("circuit_manifest.zig").Mode = .sidecar,

    pub fn init(a: std.mem.Allocator) Router {
        var router: Router = .{
            .ports = undefined,
            .traces = .empty,
            .trace_body = .empty,
        };
        for (&router.ports) |*stream| stream.* = .empty;
        _ = a;
        return router;
    }

    pub fn deinit(self: *Router, a: std.mem.Allocator) void {
        for (&self.ports) |*stream| stream.deinit(a);
        self.traces.deinit(a);
        self.trace_body.deinit(a);
    }

    pub fn feed(self: *Router, a: std.mem.Allocator, tokens: []const u32) !void {
        for (tokens) |token| {
            if (token >= port_base and token < circuit_base) {
                const offset = token - port_base;
                const port: Port = @fromBackingInt(@intCast(@as(u8, @intCast(offset / 256))));
                try self.ports[@backingInt(port)].append(a, @intCast(offset % 256));
            } else if (token >= circuit_base and token < circuit_base + 256) {
                try self.run(a, @intCast(token - circuit_base), .chain);
            }
        }
    }

    pub fn run(self: *Router, a: std.mem.Allocator, opcode: u8, port: Port) !void {
        const index = @backingInt(port);
        const input = self.ports[index].items;
        var output: [32]u8 = undefined;
        const produced: []const u8 = switch (opcode) {
            opcode_identity => input,
            opcode_sha256 => blk: {
                Sha256.hash(input, &output, .{});
                break :blk output[0..];
            },
            else => return error.UnknownCircuit,
        };
        try self.traces.append(a, .{
            .opcode = opcode,
            .port = port,
            .input_len = @intCast(input.len),
            .output_len = @intCast(produced.len),
        });
        try self.trace_body.appendSlice(a, produced);
        if (opcode != opcode_identity) {
            self.ports[index].clearRetainingCapacity();
            try self.ports[index].appendSlice(a, produced);
        }
    }

    /// SHA-256 over each trace header and the circuit output bytes.
    pub fn qworkHash(self: *const Router) [32]u8 {
        var hasher = Sha256.init(.{});
        for (self.traces.items) |trace| {
            hasher.update(&.{ trace.opcode, @backingInt(trace.port) });
            hasher.update(std.mem.asBytes(&trace.input_len));
            hasher.update(std.mem.asBytes(&trace.output_len));
        }
        hasher.update(self.trace_body.items);
        hasher.update(switch (self.mode) {
            .in_weight => "in_weight",
            .sidecar_native => "sidecar_native",
            .sidecar => "sidecar",
        });
        return hasher.finalResult();
    }
};

pub fn encode(a: std.mem.Allocator, port: Port, bytes: []const u8) ![]u32 {
    const tokens = try a.alloc(u32, bytes.len);
    for (bytes, tokens) |byte, *token| token.* = tokenId(port, byte);
    return tokens;
}

test "ports round-trip bytes and a sha256 circuit leaves a qwork hash" {
    const a = std.testing.allocator;
    const text = "hi";
    const tokens = try encode(a, .user, text);
    defer a.free(tokens);
    var router = Router.init(a);
    defer router.deinit(a);
    try router.feed(a, tokens);
    try std.testing.expectEqualStrings(text, router.ports[@backingInt(Port.user)].items);
    const chain = try encode(a, .chain, "abc");
    defer a.free(chain);
    var call = try a.alloc(u32, chain.len + 1);
    defer a.free(call);
    @memcpy(call[0..chain.len], chain);
    call[chain.len] = circuitToken(opcode_sha256);
    try router.feed(a, call);
    try std.testing.expectEqual(@as(usize, 32), router.ports[@backingInt(Port.chain)].items.len);
    var again = Router.init(a);
    defer again.deinit(a);
    try again.feed(a, tokens);
    try again.feed(a, call);
    try std.testing.expectEqualSlices(u8, &router.qworkHash(), &again.qworkHash());
    call[chain.len] = circuitToken(0);
    try std.testing.expectError(error.UnknownCircuit, router.feed(a, call[chain.len..]));
    try std.testing.expectEqual(@as(u32, port_base + 0x68), tokenId(.user, 'h'));
    const name = addedTokenName(.tools, 0x0a);
    try std.testing.expectEqualStrings("<|p1_0a|>", &name);
}

test "peer and tool bytes stay on their own ports" {
    const a = std.testing.allocator;
    var router = Router.init(a);
    defer router.deinit(a);
    const peer = try encode(a, .peer, "n");
    defer a.free(peer);
    const tools = try encode(a, .tools, "t");
    defer a.free(tools);
    try router.feed(a, peer);
    try router.feed(a, tools);
    try std.testing.expectEqualStrings("n", router.ports[2].items);
    try std.testing.expectEqualStrings("t", router.ports[1].items);
    try std.testing.expectEqual(@as(usize, 0), router.ports[0].items.len);
}
