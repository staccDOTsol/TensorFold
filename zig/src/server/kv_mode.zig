//! `--kv` selects a DeepSeek-V4.1 budget. The served cache stays the checkpoint format.

const std = @import("std");
const cli = @import("cli.zig");
const budget = @import("kv_budget.zig");

pub const Mode = budget.Mode;

pub const flags = [_]cli.Flag{
    .{ .name = "--kv", .choices = &.{ "exact", "fp8", "q8", "q4", "window", "spill", "infmem", "hrr" }, .native = true },
};

const accepted = "exact, fp8, q8, q4, window, spill, infmem or hrr";

pub fn apply(a: std.mem.Allocator, mode: *Mode, name: []const u8, value: []const u8, usage: *cli.Usage) !bool {
    if (!std.mem.eql(u8, name, "--kv")) return false;
    mode.* = std.meta.stringToEnum(Mode, value) orelse {
        usage.message = try std.fmt.allocPrint(a, "argument --kv: expected {s}: '{s}'", .{ accepted, value });
        return error.Usage;
    };
    return true;
}

test "kv flag defaults to exact and refuses an unknown mode" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var usage: cli.Usage = .{};
    const defaults = try cli.parse(a, &.{"model"}, &usage);
    try std.testing.expectEqual(Mode.exact, defaults.kv);
    const hrr = try cli.parse(a, &.{ "model", "--kv", "hrr" }, &usage);
    try std.testing.expectEqual(Mode.hrr, hrr.kv);
    try std.testing.expect(hrr.kv.experimental());
    try std.testing.expect(!hrr.kv.changesLiveCache());
    const q4 = try cli.parse(a, &.{ "model", "--kv=q4" }, &usage);
    try std.testing.expectEqual(Mode.q4, q4.kv);
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--kv", "bf16" }, &usage));
    try std.testing.expect(std.mem.indexOf(u8, usage.message, "--kv") != null);
}

test {
    _ = @import("kv_budget.zig");
}
