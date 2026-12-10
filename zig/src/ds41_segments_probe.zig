//! Tiny replay against separately verified shard 47; no assembly or full hash.
const std = @import("std");
const Segments = @import("families/deepseek_v41/engram_segments.zig").Reader;
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedPartsDirectoryAndReceipt;
    const cwd = std.Io.Dir.cwd();
    const dir = try cwd.openDir(io, args[1], .{ .follow_symlinks = false });
    defer dir.close(io);
    const file = try cwd.openFile(io, args[2], .{ .allow_directory = false });
    defer file.close(io);
    var b: [4096]u8 = undefined;
    const len = try file.length(io);
    if (len == 0 or len > b.len) return error.InvalidReceiptSize;
    const receipt = b[0..@intCast(len)];
    if (try file.readPositionalAll(io, receipt, 0) != receipt.len) return error.InvalidReceiptSize;
    var r = try Segments.openShard47(io, dir, a, receipt);
    defer r.close();
    var header_prefix: [8]u8 = undefined;
    try r.readExact(&header_prefix, 0);
    const header_size = std.mem.readInt(u64, &header_prefix, .little);
    if (header_size == 0 or header_size > 4096) return error.UnexpectedHeaderSize;
    const header = b[0..@intCast(header_size)];
    try r.readExact(header, 8);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, header, .{});
    defer parsed.deinit();
    if (parsed.value != .object or parsed.value.object.count() == 0) return error.InvalidSafetensorHeader;
    var actual: [64]u8 = undefined;
    var expected: [64]u8 = undefined;
    var passed: usize = 0;
    for (1..16) |i| {
        const boundary = @as(u64, i) * r.stride;
        try r.readExact(&actual, boundary - 32);
        if (try r.files[i - 1].readPositionalAll(io, expected[0..32], r.stride - 32) != 32 or
            try r.files[i].readPositionalAll(io, expected[32..], 0) != 32) return error.ShortDirectRead;
        if (!std.mem.eql(u8, &actual, &expected)) return error.BoundaryMismatch;
        passed += 1;
    }
    std.debug.print("PASS shard47: {d} bytes logical, safetensors header {d} bytes ({d} entries), {d}/15 all boundaries equal two direct reads; trusted receipt only, not rehashed\n", .{ r.bytes, header_size, parsed.value.object.count(), passed });
}
