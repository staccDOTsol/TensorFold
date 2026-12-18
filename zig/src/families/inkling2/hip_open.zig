//! Inkling 2 Mini on the HIP registry: one-rank NVFP4 safetensors, text only.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const config = @import("config.zig");
const base = @import("hip_native.zig");

pub const native = struct {
    pub const model_type = base.model_type;
    pub const formats = base.formats;
    pub const default_context = base.default_context;
    pub const prefill_step = base.prefill_step;
    pub const refusal = base.refusal;
    pub const open = openEngine;
    pub const follow = followRank;
    pub const Loaded = struct {
        backend: lanes.backend.Backend,
        facts: lanes.Model = .{},
        rows: u32 = 1,
        ctx: *anyopaque,
        deinit: *const fn (*anyopaque) void,
        streams: usize = 1,
        startup: []const u8,
        offer: serve.Offer = .{},
    };
};

const Own = struct {
    gpa: std.mem.Allocator,
    rt: hip.Runtime,
    ctx: hip.Context,
    ck: core.Checkpoint,
    bufs: std.ArrayList(hip.DeviceBuffer) = .empty,
    startup: []u8 = &.{},
};

fn release(ptr: *anyopaque) void {
    const o: *Own = @ptrCast(@alignCast(ptr));
    for (o.bufs.items) |*b| b.free();
    o.bufs.deinit(o.gpa);
    o.ck.close();
    o.ctx.deinit();
    o.rt.close();
    o.gpa.free(o.startup);
    o.gpa.destroy(o);
}

fn prefill(_: *anyopaque, _: *lanes.stream.Stream) anyerror!void {
    return error.Inkling2DecodeNotWired;
}
fn first(_: *anyopaque, _: *lanes.stream.Stream, _: u64) anyerror!u64 {
    return error.Inkling2DecodeNotWired;
}
fn queue(_: *anyopaque, _: *lanes.stream.Stream, _: lanes.backend.Feed, _: u64) anyerror!u64 {
    return error.Inkling2DecodeNotWired;
}
fn read(_: *anyopaque, _: u64) anyerror!u32 {
    return error.Inkling2DecodeNotWired;
}
fn verify(_: *anyopaque, _: []const lanes.backend.Window, _: []lanes.backend.Verified) anyerror!void {
    return error.Inkling2DecodeNotWired;
}
fn keep(_: *anyopaque, _: []const lanes.backend.Window, _: []const []const u32) anyerror!void {
    return error.Inkling2DecodeNotWired;
}
fn draft(_: *anyopaque, _: []const lanes.backend.DraftRequest) anyerror!void {
    return error.Inkling2DecodeNotWired;
}
fn drop(_: *anyopaque, _: *lanes.stream.Stream) void {}

const backend_vtable = lanes.backend.Backend.VTable{
    .prefill = prefill,
    .first = first,
    .queue = queue,
    .read = read,
    .verify = verify,
    .keep = keep,
    .draft = draft,
    .release = drop,
};

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn nvfp4Experts(ck: *core.Checkpoint) bool {
    for (ck.files.items) |file| for (file.names.keys(), file.names.values()) |name, entry| {
        if (std.mem.indexOf(u8, name, "w13_weight") != null and entry.dtype == .u8) return true;
    };
    return false;
}

fn openEngine(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: anytype, problem: *[]const u8) !native.Loaded {
    if (o.world > 1) return refuse(a, problem, "inkling2_loop: this HIP engine serves one rank; serve with --tp 1", .{});
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |err| {
        return refuse(a, problem, "inkling2_loop: cannot read config.json ({s})", .{@errorName(err)});
    };
    var why: config.Why = .{};
    const cfg = config.parse(gpa, text, &why) catch return refuse(a, problem, "inkling2_loop: {s}", .{why.text()});
    base.validateConfig(&cfg) catch |err| return refuse(a, problem, "inkling2_loop: {s}", .{@errorName(err)});
    const own = try gpa.create(Own);
    own.gpa = gpa;
    own.bufs = .empty;
    own.startup = &.{};
    own.rt = hip.Runtime.open() catch |err| {
        gpa.destroy(own);
        return refuse(a, problem, "inkling2_loop: HIP runtime ({s})", .{@errorName(err)});
    };
    own.ctx = hip.Context.init(&own.rt, dev.index) catch |err| {
        own.rt.close();
        gpa.destroy(own);
        return refuse(a, problem, "inkling2_loop: HIP device ({s})", .{@errorName(err)});
    };
    own.ck = core.Checkpoint.openModel(gpa, io, dir) catch |err| {
        own.ctx.deinit();
        own.rt.close();
        gpa.destroy(own);
        return refuse(a, problem, "inkling2_loop: cannot open the checkpoint ({s})", .{@errorName(err)});
    };
    errdefer release(own);
    if (!nvfp4Experts(&own.ck)) return refuse(a, problem, "inkling2_loop: expected NVFP4 expert weights (u8 w13_weight)", .{});
    var tensors: usize = 0;
    var bytes: usize = 0;
    for (own.ck.files.items) |file| for (file.names.keys()) |name| {
        if (std.mem.startsWith(u8, name, "model.visual.")) continue;
        const tensor = try own.ck.stored(name) orelse continue;
        if (tensor.bytes.len == 0) continue;
        const buf = try hip.DeviceBuffer.alloc(&own.rt, tensor.bytes.len);
        try buf.upload(0, tensor.bytes);
        try own.bufs.append(gpa, buf);
        tensors += 1;
        bytes += tensor.bytes.len;
    };
    if (tensors == 0) return refuse(a, problem, "inkling2_loop: no tensors copied to the GPU", .{});
    own.startup = try std.fmt.allocPrint(gpa, "HIP inkling2_loop NVFP4 device {d}: {d} tensors, {d} bytes on the GPU", .{ dev.index, tensors, bytes });
    const window: usize = if (o.window > 0) o.window else @intCast(base.default_context);
    return .{
        .backend = .{ .ptr = own, .vtable = &backend_vtable },
        .ctx = own,
        .deinit = release,
        .startup = own.startup,
        .offer = .{ .text_generation = true, .window = window },
    };
}

fn followRank(a: std.mem.Allocator, _: std.mem.Allocator, _: std.Io, _: hip.Device, _: []const u8, _: anytype, problem: *[]const u8) !void {
    return refuse(a, problem, "inkling2_loop: this HIP engine serves one rank; serve with --tp 1", .{});
}
