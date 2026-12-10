const std = @import("std");
const eh = @import("families/deepseek_v41/engram_hash.zig");
const Reader = @import("families/deepseek_v41/engram_segments.zig").Reader;
const Table = @import("families/deepseek_v41/engram_safetensor_rows.zig").Table;
const vendor = @import("families/deepseek_v41/engram_vendor_flat.zig");
const er = @import("families/deepseek_v41/engram_rows.zig");

pub const Paths = struct { parts: []const u8, receipt: []const u8, map: []const u8 };
pub const History = eh.History;

/// Process-lifetime caches. The serving worker asks for two rows a token (layers 1 and 14);
/// re-opening a 101 GB shard and re-parsing the 1 MB token map per token WAS the Engram cost.
var g_map: ?eh.TokenMap = null;
var g_r1: ?*Reader = null;
var g_t1: ?Table = null;
var g_t14: ?vendor.Table = null;

fn tokenMap(p: Paths, io: std.Io, a: std.mem.Allocator) !eh.TokenMap {
    if (g_map == null) {
        const blob = try std.Io.Dir.cwd().readFileAlloc(io, p.map, a, .limited(1 << 20));
        g_map = try eh.TokenMap.parse(blob);
    }
    return g_map.?;
}

pub fn readToken(p: Paths, io: std.Io, a: std.mem.Allocator, layer: usize, history: *History, token: u32) ![6144]u16 {
    const map = try tokenMap(p, io, a);
    var ids: [1][eh.columns]u32 = undefined;
    var out: [6144]u16 = undefined;
    if (layer == 14) {
        if (g_t14 == null) {
            const file_path = "C:\\models\\ds41\\deepseek-engram\\model-00048-of-00048.safetensors";
            const file = try std.Io.Dir.cwd().openFile(io, file_path, .{ .allow_directory = false });
            const pin = try std.Io.Dir.cwd().readFileAlloc(io, file_path ++ ".verified", a, .limited(256));
            g_t14 = try vendor.Table.load(file, io, a, pin);
        }
        try eh.hashChunk(history, map, eh.layers[1], &.{token}, null, &ids);
        const table = &g_t14.?;
        for (ids[0], 0..) |id, i| {
            const raw = try table.row(id);
            for (out[i * 256 ..][0..256], 0..) |*v, j| v.* = er.bf16(er.e4m3(raw.weight[j]) * er.scale(raw.scale[j / 32]));
        }
        return out;
    }
    if (layer != 1) return error.UnsupportedEngramLayer;
    if (g_t1 == null) {
        const cwd = std.Io.Dir.cwd();
        const dir = try cwd.openDir(io, p.parts, .{ .follow_symlinks = false });
        const receipt = try cwd.readFileAlloc(io, p.receipt, a, .limited(4096));
        const seg = try a.create(Reader);
        seg.* = try Reader.openShard47(io, dir, a, receipt);
        g_t1 = try Table.load(seg, a);
        g_r1 = seg;
    }
    try eh.hashChunk(history, map, eh.layers[0], &.{token}, null, &ids);
    const table = &g_t1.?;
    for (ids[0], 0..) |id, j| try table.row(id, out[j * 256 ..][0..256]);
    return out;
}
