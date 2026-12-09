//! Quantized GGUF open for the HIP and CPU servers. Q4_K_M files decode Q6_K and Q5_K here.
const std = @import("std");
const api = @import("engine_api");
const g = @import("core").gguf;
const admit = @import("core").gguf_admit;
const qwen35 = @import("core").qwen35_gguf;
const Allocator = std.mem.Allocator;

pub const isPath = admit.isGgufPath;

const State = struct {
    gpa: Allocator,
    io: std.Io,
    file: g.File,
    load: admit.Load,
    startup: []u8,
    model: ?*qwen35.Model = null,
};

fn close(ctx: *anyopaque) void {
    const s: *State = @ptrCast(@alignCast(ctx));
    if (s.model) |m| {
        m.deinit(s.io);
        s.gpa.destroy(m);
    }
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

fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
    const s: *State = @ptrCast(@alignCast(ctx));
    const model = s.model orelse {
        const ev = api.Event{ .finished = .{ .reason = .failed, .message = s.startup } };
        sink.event(sink.ctx, id, &ev);
        return;
    };
    qwen35.reset(model);
    if (req.prompt.len == 0) {
        const ev = api.Event{ .finished = .{ .reason = .failed, .message = "GGUF qwen3_5: empty prompt" } };
        sink.event(sink.ctx, id, &ev);
        return;
    }
    var clock = std.time.Timer.start() catch {
        const ev = api.Event{ .finished = .{ .reason = .failed, .message = "GGUF qwen3_5: no clock" } };
        sink.event(sink.ctx, id, &ev);
        return;
    };
    for (req.prompt) |tok| qwen35.forward(model, tok) catch {
        const ev = api.Event{ .finished = .{ .reason = .failed, .message = "GGUF qwen3_5: prompt token is outside the model" } };
        sink.event(sink.ctx, id, &ev);
        return;
    };
    var n: u32 = 0;
    var stop = false;
    while (n < req.max_tokens) : (n += 1) {
        const next = qwen35.argmax(model.logits);
        var one = [_]u32{next};
        const ev = api.Event{ .tokens = &one };
        sink.event(sink.ctx, id, &ev);
        for (req.eos) |end| if (end == next) {
            stop = true;
        };
        if (stop) break;
        qwen35.forward(model, next) catch break;
    }
    const secs = @as(f64, @floatFromInt(clock.read())) / 1e9;
    const rate = if (secs > 0) @as(f64, @floatFromInt(req.prompt.len + n)) / secs else 0;
    const message = std.fmt.allocPrint(s.gpa, "GGUF qwen3_5: {d:.2} tok/s over {d} tokens", .{ rate, req.prompt.len + n }) catch s.startup;
    const done = api.Event{ .finished = .{ .reason = if (stop) .stop else .length, .message = message } };
    sink.event(sink.ctx, id, &done);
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
    var model: ?*qwen35.Model = null;
    var note = startup;
    if (load.report.family == .qwen3_5) {
        if (qwen35.open(gpa, io, o.dir, 256)) |loaded| {
            const box = try gpa.create(qwen35.Model);
            box.* = loaded;
            model = box;
            note = std.fmt.allocPrint(gpa, "GGUF qwen3_5: {d} layers, {d} vocabulary rows", .{ loaded.spec.layers, loaded.spec.vocab }) catch startup;
            if (note.ptr != startup.ptr) gpa.free(startup);
        } else |err| {
            note = std.fmt.allocPrint(gpa, "GGUF qwen3_5 is admitted, the layer forward refused ({s})", .{@errorName(err)}) catch startup;
            if (note.ptr != startup.ptr) gpa.free(startup);
        }
    }
    const state = try gpa.create(State);
    state.* = .{ .gpa = gpa, .io = io, .file = file, .load = load, .startup = note, .model = model };
    return .{ .engine = .{ .ctx = state, .vtable = &vtable }, .close = close, .ctx = state };
}
