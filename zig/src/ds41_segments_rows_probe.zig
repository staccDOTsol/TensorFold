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
    const rows = @import("families/deepseek_v41/engram_safetensor_rows.zig");
    const table = try rows.Table.load(&r, a);
    const ids = [_]u64{ 0, 1, 489746, (6345946934 - 664) / 256, (15 * 6345946934 - 664) / 256, rows.count / 2, rows.count - 1 };
    for (ids) |id| {
        const raw = try table.raw(id);
        var w: [256]u8 = undefined;
        var sc: [8]u8 = undefined;
        try direct(&r, &w, 664 + id * 256);
        try direct(&r, &sc, 98305579672 + id * 8);
        if (!std.mem.eql(u8, &raw.weight, &w) or !std.mem.eql(u8, &raw.scale, &sc)) return error.RawRowMismatch;
        var result: [256]u16 = undefined;
        try table.row(id, &result);
        for (result, 0..) |v, j| if (v != decode(w[j], sc[j / 32])) return error.DequantMismatch;
    }
    if (table.raw(rows.count)) |_| return error.AcceptedBadRow else |err| if (err != error.EngramRowOutsideShard) return err;
    std.debug.print("PASS shard47 layer1 Engram: {d} actual rows, {d} raw+BF16 values matched independent addressing/exponent oracle\n", .{ ids.len, ids.len * 256 });
}
fn direct(r: *const Segments, dst: []u8, at: u64) !void {
    for (dst, 0..) |*b, i| {
        const p = at + i;
        if (try r.files[@intCast(p / 6345946934)].readPositionalAll(r.io, @as(*[1]u8, @ptrCast(b)), p % 6345946934) != 1) return error.ShortDirectRead;
    }
}
fn decode(b: u8, s: u8) u16 {
    const e = (b >> 3) & 15;
    const m = b & 7;
    if (s == 255 or (e == 15 and m == 7)) return 0xffff;
    const sign: f64 = if (b >= 128) -1 else 1;
    const value = if (e == 0) @as(f64, @floatFromInt(m)) / 512 else 1 + @as(f64, @floatFromInt(m)) / 8;
    const power = @as(i32, s) - 127 + if (e == 0) @as(i32, 0) else @as(i32, e) - 7;
    const bits: u32 = @bitCast(@as(f32, @floatCast(sign * std.math.ldexp(value, power))));
    const hi = bits >> 16;
    const tail = bits & 0xffff;
    return @intCast(hi + @intFromBool(tail > 32768 or (tail == 32768 and hi & 1 != 0)));
}
