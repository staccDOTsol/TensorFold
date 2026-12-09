//! Quantized GGUF open for the HIP and CPU servers. Q4_K_M files decode Q6_K and Q5_K here.
const std = @import("std");
const api = @import("engine_api");
const g = @import("core").gguf;
const admit = @import("core").gguf_admit;
const Allocator = std.mem.Allocator;

pub const isPath = admit.isGgufPath;

const State = struct {
    gpa: Allocator,
    io: std.Io,
    file: g.File,
    load: admit.Load,
    startup: []u8,
};

fn close(ctx: *anyopaque) void {
    const s: *State = @ptrCast(@alignCast(ctx));
    s.gpa.free(s.startup);
    s.load.deinit();
    s.file.close(s.io);
    s.gpa.destroy(s);
}

fn info(ctx: *anyopaque) api.Info {
    const s: *State = @ptrCast(@alignCast(ctx));
    return .{
        .name = "gguf",
        .startup = s.startup,
        .context_window = 4096,
        .lanes = 1,
        .text_generation = true,
        .plain_only = true,
    };
}

fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
    const s: *State = @ptrCast(@alignCast(ctx));
    const ev = api.Event{ .finished = .{ .reason = .failed, .message = s.startup } };
    sink.event(sink.ctx, id, &ev);
}

fn cancel(_: *anyopaque, _: api.Id) void {}

fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
    out.* = .{};
}

fn memory(ctx: *anyopaque, _: bool) ?api.Memory {
    const s: *State = @ptrCast(@alignCast(ctx));
    return .{ .active = s.file.map.memory.len };
}

const vtable = api.Engine.VTable{
    .info = info,
    .submit = submit,
    .cancel = cancel,
    .status = status,
    .memory = memory,
};

fn fail(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) ?api.Opened {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return null;
}

/// Open a quantized GGUF. A non-GGUF path returns null and leaves `problem` alone.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!isPath(o.dir)) return null;
    var file = g.File.open(gpa, io, o.dir, .{}) catch |err| {
        return fail(a, problem, "GGUF {s}: {s}", .{ o.dir, @errorName(err) });
    };
    errdefer file.close(io);
    var load = admit.admit(gpa, file.map.memory, o.dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(a, problem, "GGUF {s}: {s}", .{ o.dir, @errorName(err) }),
    };
    errdefer load.deinit();
    const startup = try std.fmt.allocPrint(gpa, "GGUF {s}: {d} tensors, {d} quantized blocks decoded, Q6_K {s}, Q5_K {s}", .{
        load.report.model_type,
        load.report.tensors,
        load.report.quantized,
        if (load.report.q6k) "yes" else "no",
        if (load.report.q5k) "yes" else "no",
    });
    const state = try gpa.create(State);
    state.* = .{ .gpa = gpa, .io = io, .file = file, .load = load, .startup = startup };
    return .{ .engine = .{ .ctx = state, .vtable = &vtable }, .close = close, .ctx = state };
}
