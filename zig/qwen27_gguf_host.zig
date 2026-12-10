//! Serialized GGUF family checks run the same adapter exported by the native family.
test {
    _ = @import("src/families/qwen27/gguf_test.zig");
}

test "Qwen27 GGUF: a missing file is named, and a quantized Q6_K file is admitted" {
    const std = @import("std");
    const a = std.testing.allocator;
    var p: []const u8 = "";
    try std.testing.expectEqual(null, try @import("server_hub").resolve(a, std.testing.io, null, "missing.gguf", &p));
    defer a.free(p);
    try std.testing.expect(std.mem.startsWith(u8, p, "no such GGUF file"));
    var f = @import("core").gguf_test_fixture.Fixture.init(1, 1);
    f.kv("general.architecture", .{ .string = "qwen35" });
    f.tensor("blk.0.ffn_down.weight", &.{256}, .q6_k, 0);
    const header = f.len;
    f.finish(32, 210);
    const data = std.mem.alignForward(usize, header, 32);
    std.mem.writeInt(u16, f.bytes[data + 208 ..][0..2], 0x3c00, .little);
    f.bytes[data + 192] = 1;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.gguf", .data = f.slice() });
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/model.gguf", .{tmp.sub_path});
    defer a.free(path);
    const got = try @import("server_hub").resolve(a, std.testing.io, null, path, &p);
    try std.testing.expectEqualStrings(path, got.?);
}
