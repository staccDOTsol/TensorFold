//! A lone .gguf file's tokenizer.ggml.* metadata, as the HfText the server already encodes with.
const std = @import("std");
const gguf = @import("core").gguf;
const built = @import("core").gguf_tok;
const tokenizer = @import("tokenizer");
const HfText = @import("hf_text.zig").HfText;
const Allocator = std.mem.Allocator;

pub fn load(gpa: Allocator, io: std.Io, path: []const u8, pa: Allocator, problem: *[]const u8) !*HfText {
    var file = gguf.File.open(gpa, io, path, .{}) catch |err| {
        problem.* = try std.fmt.allocPrint(pa, "cannot read GGUF tokenizer ({s})", .{@errorName(err)});
        return error.Load;
    };
    defer file.close(io);
    const text = built.jsonFrom(gpa, &file.document) catch |err| {
        problem.* = try std.fmt.allocPrint(pa, "GGUF tokenizer metadata is incomplete ({s})", .{@errorName(err)});
        return error.Load;
    };
    defer gpa.free(text);
    const t = try gpa.create(HfText);
    t.* = .{ .gpa = gpa, .arena = .init(gpa), .tok = undefined, .source = "gguf" };
    t.tok = tokenizer.parse(gpa, text) catch |err| {
        t.arena.deinit();
        gpa.destroy(t);
        problem.* = try std.fmt.allocPrint(pa, "GGUF tokenizer could not be built ({s})", .{@errorName(err)});
        return error.Load;
    };
    if (built.eos(&file.document)) |id| {
        const ids = try t.arena.allocator().alloc(u32, 1);
        ids[0] = id;
        t.eos = ids;
    }
    return t;
}

test "GGUF tokenizer encodes Hello as llama.cpp does" {
    const path = "/tmp/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return;
    var problem: []const u8 = "";
    const text = load(std.testing.allocator, std.testing.io, path, std.testing.allocator, &problem) catch |err| {
        std.debug.print("gguf tokenizer: {s} {s}\n", .{ @errorName(err), problem });
        return err;
    };
    defer text.deinit();
    const ids = try text.tok.encode(std.testing.allocator, "Hello");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{9419}, ids);
}
