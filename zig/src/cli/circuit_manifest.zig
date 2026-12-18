//! Per-checkpoint circuit route from qwencoin-circuits.json. Family is not read. Same rules as the server copy.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const file_name = "qwencoin-circuits.json";

pub const Mode = enum { in_weight, sidecar_native, sidecar };

pub const Decision = struct {
    mode: Mode,
    reason: []const u8,
    owned: bool = false,

    pub fn deinit(self: Decision, a: std.mem.Allocator) void {
        if (self.owned) a.free(self.reason);
    }

    pub fn name(self: Decision) []const u8 {
        return switch (self.mode) {
            .in_weight => "in_weight",
            .sidecar_native => "sidecar_native",
            .sidecar => "sidecar",
        };
    }
};

const abc_hex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

pub fn hashlibMatches(input: []const u8, hex: []const u8) bool {
    var digest: [32]u8 = undefined;
    Sha256.hash(input, &digest, .{});
    var encoded: [64]u8 = undefined;
    const text = std.fmt.bufPrint(&encoded, "{x}", .{digest}) catch return false;
    return std.mem.eql(u8, text, hex);
}

/// `bytes` is the manifest. `family` is accepted and ignored.
pub fn decide(a: std.mem.Allocator, bytes: []const u8, family: []const u8) !Decision {
    _ = family;
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch {
        return .{ .mode = .sidecar, .reason = "circuit manifest is not JSON" };
    };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .mode = .sidecar, .reason = "circuit manifest is not an object" };
    const root = parsed.value.object;
    const body = if (root.get("sha256")) |nested| nested else parsed.value;
    if (body != .object) return .{ .mode = .sidecar, .reason = "circuit manifest has no sha256 record" };
    const row = body.object;
    const kept = if (row.get("kept")) |v| (if (v == .string) v.string else "") else "";
    const reason_text = if (row.get("reason")) |v| (if (v == .string) v.string else "") else "";
    if (std.mem.eql(u8, kept, "sidecar_native")) {
        const why = if (reason_text.len > 0) reason_text else "circuit tensors sit outside the layer weights";
        return .{ .mode = .sidecar_native, .reason = try a.dupe(u8, why), .owned = true };
    }
    if (!std.mem.eql(u8, kept, "in_weight")) {
        const why = if (reason_text.len > 0) reason_text else "manifest kept the sidecar";
        return .{ .mode = .sidecar, .reason = try a.dupe(u8, why), .owned = true };
    }
    const base_ok = if (row.get("base_ok")) |v| v == .bool and v.bool else false;
    if (!base_ok) {
        const why = if (reason_text.len > 0) reason_text else "base outputs moved";
        return .{ .mode = .sidecar, .reason = try a.dupe(u8, why), .owned = true };
    }
    if (!hashlibMatches("abc", abc_hex)) return .{ .mode = .sidecar, .reason = "hashlib mismatch" };
    if (row.get("tests")) |tests| if (tests == .array) {
        for (tests.array.items) |item| {
            if (item != .object) return .{ .mode = .sidecar, .reason = "hashlib mismatch on the recorded test set" };
            const input = if (item.object.get("input")) |v| (if (v == .string) v.string else "") else "";
            const hex = if (item.object.get("sha256")) |v| (if (v == .string) v.string else "") else "";
            if (!hashlibMatches(input, hex)) return .{ .mode = .sidecar, .reason = "hashlib mismatch on the recorded test set" };
        }
    };
    const why = if (reason_text.len > 0) reason_text else "hashlib matched and base outputs stayed inside tolerance";
    return .{ .mode = .in_weight, .reason = try a.dupe(u8, why), .owned = true };
}

pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Decision {
    const path = try std.fs.path.join(a, &.{ dir, file_name });
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |e| switch (e) {
        error.FileNotFound => return .{ .mode = .sidecar, .reason = "no circuit manifest" },
        else => return .{ .mode = .sidecar, .reason = "circuit manifest could not be read" },
    };
    defer a.free(bytes);
    return decide(a, bytes, "");
}

test "a passing manifest stays in weight and the family string is ignored" {
    const a = std.testing.allocator;
    const body =
        \\{"family":"qwen4_moe","sha256":{"kept":"in_weight","base_ok":true,"reason":"verified","tests":[{"input":"abc","sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]}}
    ;
    const qwen4 = try decide(a, body, "qwen4_moe");
    defer qwen4.deinit(a);
    const qwen35 = try decide(a, body, "qwen3_5");
    defer qwen35.deinit(a);
    try std.testing.expectEqual(Mode.in_weight, qwen4.mode);
    try std.testing.expectEqual(Mode.in_weight, qwen35.mode);
    try std.testing.expectEqualStrings("verified", qwen4.reason);
}

test "base regression, a bad digest, and a missing file stay on the sidecar" {
    const a = std.testing.allocator;
    const moved = try decide(a, "{\"sha256\":{\"kept\":\"in_weight\",\"base_ok\":false,\"reason\":\"greedy tokens moved\"}}", "qwen3_5");
    defer moved.deinit(a);
    try std.testing.expectEqual(Mode.sidecar, moved.mode);
    try std.testing.expectEqualStrings("greedy tokens moved", moved.reason);
    const bad = try decide(a, "{\"kept\":\"in_weight\",\"base_ok\":true,\"tests\":[{\"input\":\"abc\",\"sha256\":\"00\"}]}", "");
    defer bad.deinit(a);
    try std.testing.expectEqual(Mode.sidecar, bad.mode);
    try std.testing.expectEqualStrings("hashlib mismatch on the recorded test set", bad.reason);
    try std.testing.expect(hashlibMatches("abc", abc_hex));
    const native = try decide(a, "{\"sha256\":{\"kept\":\"sidecar_native\",\"reason\":\"outside the layer weights\"}}", "qwen4_moe");
    defer native.deinit(a);
    try std.testing.expectEqual(Mode.sidecar_native, native.mode);
}
