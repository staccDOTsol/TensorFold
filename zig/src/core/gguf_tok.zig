//! tokenizer.ggml.* as a tokenizer.json document the existing BPE parser already reads.
const std = @import("std");
const gguf = @import("gguf.zig");

const qwen_split = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

fn writeString(w: *std.Io.Writer, s: []const u8) !void {
    try std.json.Stringify.encodeJsonString(s, .{}, w);
}

/// A Qwen2-style tokenizer.json. Control and user-defined pieces are added tokens.
pub fn jsonFrom(a: std.mem.Allocator, doc: *const gguf.Document) ![]u8 {
    const tok = try doc.tokenizer();
    const tokens = tok.tokens orelse return error.MissingGgufTokenizer;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{");
    var it = tokens.iterator();
    var i: usize = 0;
    while (try it.next()) |v| : (i += 1) {
        if (v != .string) return error.BadGgufTokenizer;
        if (i != 0) try w.writeByte(',');
        try writeString(w, v.string);
        try w.print(":{d}", .{i});
    }
    try w.writeAll("},\"merges\":[");
    if (tok.merges) |merges| {
        var mit = merges.iterator();
        var first = true;
        while (try mit.next()) |v| {
            if (v != .string) return error.BadGgufTokenizer;
            if (!first) try w.writeByte(',');
            first = false;
            try writeString(w, v.string);
        }
    }
    try w.writeAll("]},\"added_tokens\":[");
    if (tok.types) |types| {
        var tit = types.iterator();
        var id: usize = 0;
        var first = true;
        var tokens_again = tokens.iterator();
        while (try tit.next()) |v| : (id += 1) {
            const piece_v = (try tokens_again.next()) orelse return error.BadGgufTokenizer;
            if (piece_v != .string) return error.BadGgufTokenizer;
            const kind = v.unsigned() catch return error.BadGgufTokenizer;
            if (kind != 3 and kind != 4) continue;
            if (!first) try w.writeByte(',');
            first = false;
            try w.print("{{\"id\":{d},\"content\":", .{id});
            try writeString(w, piece_v.string);
            try w.writeAll(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}");
        }
    }
    try w.writeAll("],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
    try writeString(w, qwen_split);
    try w.writeAll("},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}}");
    return out.toOwnedSlice();
}

pub fn eos(doc: *const gguf.Document) ?u32 {
    const tok = doc.tokenizer() catch return null;
    const id = tok.eos orelse return null;
    if (id > std.math.maxInt(u32)) return null;
    return @intCast(id);
}
