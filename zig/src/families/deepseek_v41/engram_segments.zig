//! Positional access to a preverified concatenated artifact; never assembles it.
const std = @import("std");
const Part = struct { name: []const u8, bytes: u64 };
const Manifest = struct {
    artifact: []const u8,
    sha256: []const u8,
    bytes: u64,
    method: []const u8,
    checkedUtc: []const u8,
    parts: []const Part,
};
const Pin = struct { artifact: []const u8, sha256: []const u8, bytes: u64, stride: u64, count: usize };
const shard47: Pin = .{
    .artifact = "model-00047-of-00048.safetensors",
    .sha256 = "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5",
    .bytes = 101535150936,
    .stride = 6345946934,
    .count = 16,
};

pub const Reader = struct {
    files: [16]std.Io.File = undefined,
    io: std.Io,
    bytes: u64,
    stride: u64,
    opened: usize = 0,

    /// Receipt must be from the verifier for these exact immutable backing files.
    /// This checks the pin/layout and opens stable handles, not a fresh byte hash.
    /// Same-sized replacement before opening isn't detectable via this receipt.
    pub fn openShard47(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, receipt: []const u8) !Reader {
        return open(io, dir, a, receipt, shard47);
    }

    fn open(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, receipt: []const u8, pin: Pin) !Reader {
        if (receipt.len > 4096 or pin.count == 0 or pin.count > 16 or pin.bytes == 0 or pin.stride == 0 or
            (pin.bytes - 1) / pin.stride + 1 != pin.count) return error.InvalidLayout;
        const parsed = try std.json.parseFromSlice(Manifest, a, receipt, .{});
        defer parsed.deinit();
        const m = parsed.value;
        if (!std.mem.eql(u8, m.artifact, pin.artifact) or !std.mem.eql(u8, m.sha256, pin.sha256) or m.bytes != pin.bytes or
            m.checkedUtc.len == 0 or !std.mem.eql(u8, m.method, "streaming SHA-256 over validated seg-00..seg-15 concatenation"))
            return error.UnpinnedReceipt;
        if (m.parts.len != pin.count) return error.InvalidLayout;
        var out: Reader = .{ .io = io, .bytes = pin.bytes, .stride = pin.stride };
        errdefer out.close();
        for (m.parts, 0..) |p, i| {
            var name_buf: [6]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "seg-{d:0>2}", .{i});
            const len = @min(pin.stride, pin.bytes - @as(u64, i) * pin.stride);
            if (!std.mem.eql(u8, p.name, name) or p.bytes != len) return error.InvalidLayout;
            const file = try dir.openFile(io, name, .{ .allow_directory = false });
            out.files[i] = file;
            out.opened += 1;
            if (try file.length(io) != len) return error.BackingLengthMismatch;
        }
        return out;
    }

    pub fn close(self: *Reader) void {
        for (self.files[0..self.opened]) |f| f.close(self.io);
        self.opened = 0;
    }

    /// Reads a half-open logical range, spanning as many segments as needed.
    pub fn readExact(self: *const Reader, dst: []u8, offset: u64) !void {
        if (self.opened == 0) return error.ReaderClosed;
        if (offset > self.bytes or dst.len > self.bytes - offset) return error.OutOfBounds;
        var done: usize = 0;
        while (done < dst.len) {
            const at = offset + done;
            const local = at % self.stride;
            const n: usize = @intCast(@min(dst.len - done, self.stride - local));
            if (try self.files[@intCast(at / self.stride)].readPositionalAll(self.io, dst[done..][0..n], local) != n)
                return error.ShortRead;
            done += n;
        }
    }
};

const fixture_pin: Pin = .{ .artifact = "fixture", .sha256 = "trusted", .bytes = 8, .stride = 3, .count = 3 };
const receipt_prefix =
    "{\"artifact\":\"fixture\",\"sha256\":\"trusted\",\"bytes\":8," ++
    "\"method\":\"streaming SHA-256 over validated seg-00..seg-15 concatenation\",\"checkedUtc\":\"now\",\"parts\":[";
const fixture_receipt = receipt_prefix ++ "{\"name\":\"seg-00\",\"bytes\":3},{\"name\":\"seg-01\",\"bytes\":3},{\"name\":\"seg-02\",\"bytes\":2}]}";

test "ordered extent reads across two boundaries and refuses overrun" {
    const io = std.testing.io;
    var t = std.testing.tmpDir(.{});
    defer t.cleanup();
    for ([_][]const u8{ "abc", "def", "gh" }, [_][]const u8{ "seg-00", "seg-01", "seg-02" }) |data, name|
        try t.dir.writeFile(io, .{ .sub_path = name, .data = data });
    var r = try Reader.open(io, t.dir, std.testing.allocator, fixture_receipt, fixture_pin);
    defer r.close();
    var out: [6]u8 = undefined;
    try r.readExact(&out, 1);
    try std.testing.expectEqualStrings("bcdefg", &out);
    try r.readExact(out[0..2], 6);
    try std.testing.expectEqualStrings("gh", out[0..2]);
    try r.readExact(out[0..0], 8);
    try std.testing.expectError(error.OutOfBounds, r.readExact(out[0..1], 8));
    try std.testing.expectError(error.OutOfBounds, r.readExact(out[0..0], std.math.maxInt(u64)));
}
test "missing, truncated, reordered and unpinned layouts fail closed" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var t = std.testing.tmpDir(.{});
    defer t.cleanup();
    try t.dir.writeFile(io, .{ .sub_path = "seg-00", .data = "abc" });
    try std.testing.expectError(error.FileNotFound, Reader.open(io, t.dir, a, fixture_receipt, fixture_pin));
    try t.dir.writeFile(io, .{ .sub_path = "seg-01", .data = "de" });
    try std.testing.expectError(error.BackingLengthMismatch, Reader.open(io, t.dir, a, fixture_receipt, fixture_pin));
    for ([_][]const u8{ "def", "gh" }, [_][]const u8{ "seg-01", "seg-02" }) |data, name|
        try t.dir.writeFile(io, .{ .sub_path = name, .data = data });
    const swapped = receipt_prefix ++ "{\"name\":\"seg-01\",\"bytes\":3},{\"name\":\"seg-00\",\"bytes\":3},{\"name\":\"seg-02\",\"bytes\":2}]}";
    try std.testing.expectError(error.InvalidLayout, Reader.open(io, t.dir, a, swapped, fixture_pin));
    var pin = fixture_pin;
    pin.sha256 = "different";
    try std.testing.expectError(error.UnpinnedReceipt, Reader.open(io, t.dir, a, fixture_receipt, pin));
}
