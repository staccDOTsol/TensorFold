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

/// Direct-mapped row cache: the engram gate reads 24 rows of 256 values per layer per token out of a
/// 95 GB shard, and the hashed ids repeat heavily across tokens, so most reads hit RAM instead of disk.
const Row = [256]u16;
const CacheLine = struct { key: u64 = 0, val: Row = undefined };
var g_rows: ?[]CacheLine = null;

fn rowCache(a: std.mem.Allocator) ![]CacheLine {
    if (g_rows == null) {
        const n = 1 << 16;
        const lines = try a.alloc(CacheLine, n);
        for (lines) |*l| l.key = 0;
        g_rows = lines;
    }
    return g_rows.?;
}

fn slotOf(lines: []CacheLine, key: u64) *CacheLine {
    const h = (key *% 0x9E3779B97F4A7C15) >> 48;
    return &lines[@intCast(h & (lines.len - 1))];
}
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
        const lines = try rowCache(a);
        for (ids[0], 0..) |iid, i| {
            const id: u64 = iid;
            const key = (14 << 56) | id;
            const slot = slotOf(lines, key);
            if (slot.key != key) {
                const raw = try table.row(id);
                var tmp: Row = undefined;
                for (&tmp, 0..) |*v, j| v.* = er.bf16(er.e4m3(raw.weight[j]) * er.scale(raw.scale[j / 32]));
                slot.val = tmp;
                slot.key = key;
            }
            out[i * 256 ..][0..256].* = slot.val;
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
    const lines = try rowCache(a);
    for (ids[0], 0..) |iid, j| {
        const id: u64 = iid;
        const key = (1 << 56) | id;
        const slot = slotOf(lines, key);
        if (slot.key != key) {
            try table.row(id, &slot.val);
            slot.key = key;
        }
        out[j * 256 ..][0..256].* = slot.val;
    }
    return out;
}
