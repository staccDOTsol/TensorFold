//! Same-family draft pairs. A sidecar attaches only from the local cache.

const std = @import("std");
const table = @import("fleet_drafter_table.zig");

pub const Row = table.Row;
pub const rows = table.rows;

fn matches(path: []const u8, repo: []const u8) bool {
    if (std.mem.eql(u8, path, repo) or std.mem.endsWith(u8, path, repo)) return true;
    var slug: [128]u8 = undefined;
    const n = std.mem.replacementSize(u8, repo, "/", "--");
    if (n > slug.len) return false;
    _ = std.mem.replace(u8, repo, "/", "--", slug[0..n]);
    return std.mem.indexOf(u8, path, slug[0..n]) != null;
}

pub fn pair(path: []const u8) ?Row {
    var found: ?Row = null;
    for (rows) |row| {
        if (!matches(path, row.target)) continue;
        if (found == null or row.target.len > found.?.target.len) found = row;
    }
    return found;
}

pub fn sidecar(path: []const u8) ?[]const u8 {
    const row = pair(path) orelse return null;
    if (row.kind != .sidecar) return null;
    return row.draft;
}

test "pqhaz pairs with dspark and a qwen3 32B with the 4B sidecar" {
    const ds = "models--staccs--DeepSeek-V4.1-Flash-1017-abliterated-pqhaz-lecore-vq11cal-GGUF";
    const row = pair(ds).?;
    try std.testing.expectEqualStrings("dspark", row.draft);
    try std.testing.expect(row.kind == .mtp);
    try std.testing.expect(sidecar(ds) == null);
    const qwen = pair("staccs/Qwen3-32B-lecore-GGUF").?;
    try std.testing.expectEqualStrings("staccs/Qwen3-4B-Instruct-2507-Qwencoin", qwen.draft);
    try std.testing.expectEqualStrings(qwen.draft, sidecar("staccs/Qwen3-32B-lecore-GGUF").?);
    try std.testing.expect(pair("/tmp/unrelated") == null);
}
