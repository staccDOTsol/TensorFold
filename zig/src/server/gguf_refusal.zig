//! A .gguf path is admitted when it is quantized and names a served family. Full precision is refused.
const std = @import("std");
const g = @import("core").gguf;
const admit = @import("core").gguf_admit;
const Allocator = std.mem.Allocator;

pub const isGguf = admit.isGgufPath;

fn text(a: Allocator, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.allocPrint(a, fmt, args);
}

/// Why `path` cannot be served, or null when it is not a GGUF path or the file is a quantized checkpoint.
pub fn block(a: Allocator, io: std.Io, path: []const u8, problem: *[]const u8) !?[]const u8 {
    if (!isGguf(path)) return null;
    var file = g.File.open(a, io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return try text(a, "no such GGUF file: {s}", .{path}),
        else => return try text(a, "GGUF {s}: {s}", .{ path, @errorName(err) }),
    };
    defer file.close(io);
    var load = admit.admit(a, file.map.memory, path) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FullPrecision => return "full-precision GGUF is not served; use a quantized checkpoint",
        error.UnknownArchitecture => return try text(a, "GGUF {s}: architecture is not served", .{path}),
        else => return try text(a, "GGUF {s}: {s}", .{ path, @errorName(err) }),
    };
    defer load.deinit();
    _ = problem;
    return null;
}

/// The registry model_type for an admitted GGUF file.
pub fn modelType(a: Allocator, io: std.Io, path: []const u8, problem: *[]const u8) ![]const u8 {
    var file = g.File.open(a, io, path, .{}) catch |err| {
        problem.* = try text(a, "GGUF {s}: {s}", .{ path, @errorName(err) });
        return error.BadGguf;
    };
    defer file.close(io);
    var load = admit.admit(a, file.map.memory, path) catch |err| {
        problem.* = try text(a, "GGUF {s}: {s}", .{ path, @errorName(err) });
        return error.BadGguf;
    };
    defer load.deinit();
    return load.report.model_type;
}
