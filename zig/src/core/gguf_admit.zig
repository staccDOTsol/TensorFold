//! Admit a quantized GGUF into one served family. Full-precision matrices are refused.
const std = @import("std");
const g = @import("gguf.zig");
const affine = @import("gguf_repack.zig");
const iq = @import("gguf_iq.zig");
const lecore = @import("lecore_vq.zig");

pub const Family = enum { qwen3, qwen3_5, qwen4, inkling2, ergo, glm, gpt_oss, deepseek_v41 };

pub const Report = struct {
    family: Family,
    /// The model_type the server registry already lists, or the one this load registers.
    model_type: []const u8,
    architecture: []const u8,
    tensors: usize,
    router: bool = false,
    experts: bool = false,
    shared_expert: bool = false,
    codebook_entries: usize = 0,
    lecore_bits: u8 = 0,
    quantized: usize = 0,
    q5k: bool = false,
    q6k: bool = false,
};

pub const Load = struct {
    doc: g.Document,
    report: Report,

    pub fn deinit(self: *Load) void {
        self.doc.deinit();
        self.* = undefined;
    }
};

const Arch = struct { text: []const u8, family: Family, model_type: []const u8 };
const arches = [_]Arch{
    .{ .text = "qwen3", .family = .qwen3, .model_type = "qwen3" },
    .{ .text = "qwen35", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen3_5", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen36", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen3_6", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen38", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen3_8", .family = .qwen3_5, .model_type = "qwen3_5" },
    .{ .text = "qwen4", .family = .qwen4, .model_type = "qwen4_exp" },
    .{ .text = "qwen4moe", .family = .qwen4, .model_type = "qwen4_exp" },
    .{ .text = "qwen4_moe", .family = .qwen4, .model_type = "qwen4_exp" },
    .{ .text = "qwen4exp", .family = .qwen4, .model_type = "qwen4_exp" },
    .{ .text = "qwen4_exp", .family = .qwen4, .model_type = "qwen4_exp" },
    .{ .text = "inkling", .family = .inkling2, .model_type = "inkling2_loop" },
    .{ .text = "inkling2", .family = .inkling2, .model_type = "inkling2_loop" },
    .{ .text = "inkling2_loop", .family = .inkling2, .model_type = "inkling2_loop" },
    .{ .text = "ergo", .family = .ergo, .model_type = "ergo" },
    .{ .text = "gptoss", .family = .gpt_oss, .model_type = "gpt_oss" },
    .{ .text = "gpt_oss", .family = .gpt_oss, .model_type = "gpt_oss" },
    .{ .text = "gpt-oss", .family = .gpt_oss, .model_type = "gpt_oss" },
    .{ .text = "glm", .family = .glm, .model_type = "glm4" },
    .{ .text = "glm4", .family = .glm, .model_type = "glm4" },
    .{ .text = "glm5", .family = .glm, .model_type = "glm4" },
    .{ .text = "chatglm", .family = .glm, .model_type = "glm4" },
    .{ .text = "glm5_next", .family = .glm, .model_type = "glm4" },
    .{ .text = "deepseek", .family = .deepseek_v41, .model_type = "deepseek_v41" },
    .{ .text = "deepseek2", .family = .deepseek_v41, .model_type = "deepseek_v41" },
    .{ .text = "deepseek_v4", .family = .deepseek_v41, .model_type = "deepseek_v41" },
    .{ .text = "deepseek_v41", .family = .deepseek_v41, .model_type = "deepseek_v41" },
};

fn eq(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}
fn has(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or hay.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i..][0..needle.len], needle)) return true;
    }
    return false;
}
fn metaString(doc: *const g.Document, key: []const u8) ?[]const u8 {
    const v = doc.get(key) orelse return null;
    return if (v == .string) v.string else null;
}
fn metaUint(doc: *const g.Document, key: []const u8) ?u64 {
    const v = doc.get(key) orelse return null;
    return v.unsigned() catch null;
}

fn namedFamily(doc: *const g.Document, path: []const u8) ?Arch {
    const arch = metaString(doc, "general.architecture") orelse "";
    for (arches) |a| if (eq(arch, a.text)) return a;
    const name = metaString(doc, "general.name") orelse metaString(doc, "general.basename") orelse "";
    const blob = if (name.len > 0) name else path;
    if (has(blob, "inkling") or has(path, "inkling")) return arches[12];
    if (has(blob, "ergo") or has(path, "ergo")) return arches[15];
    if (has(blob, "gpt-oss") or has(blob, "gpt_oss") or has(path, "gpt-oss")) return arches[16];
    if (has(blob, "deepseek") or has(path, "deepseek")) return arches[24];
    if (has(blob, "qwen4") or has(path, "qwen4")) return arches[7];
    if (has(blob, "qwen3.5") or has(blob, "qwen3_5") or has(path, "qwen3.5")) return arches[1];
    return null;
}

fn dense(kind: g.TensorKind) bool {
    return switch (kind) {
        .f32, .f16, .bf16, .f64 => true,
        else => false,
    };
}
fn quantized(kind: g.TensorKind) bool {
    return switch (kind) {
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => true,
        .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs, .mxfp4 => true,
        else => false,
    };
}

fn decodeOne(t: g.Tensor) !void {
    const b = t.kind.block();
    if (t.bytes.len < b.bytes) return error.TruncatedTensor;
    var buf: [256]f32 = undefined;
    const out = buf[0..b.values];
    switch (t.kind) {
        .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs, .mxfp4 => try iq.decode(t.kind, t.bytes[0..b.bytes], out),
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => {
            switch (t.kind) {
                inline .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => |k| try affine.decodeBlock(k, t.bytes[0..b.bytes], out),
                else => unreachable,
            }
        },
        else => return error.UnsupportedQuant,
    }
}

fn codebookEntries(t: g.Tensor) usize {
    if (t.kind != .f32 and t.kind != .f16) return 0;
    var n: usize = 1;
    for (t.shape[0..t.rank]) |d| n = std.math.mul(usize, n, std.math.cast(usize, d) orelse return 0) catch return 0;
    if (t.rank >= 2) {
        const last = std.math.cast(usize, t.shape[t.rank - 1]) orelse return 0;
        if (last == 0) return 0;
        return n / last;
    }
    return n;
}

/// Parse `bytes`, refuse a full-precision matrix, and decode one block of every quantized tensor.
pub fn admit(gpa: std.mem.Allocator, bytes: []const u8, path: []const u8) !Load {
    var doc = try g.Document.parse(gpa, bytes, .{});
    errdefer doc.deinit();
    const which = namedFamily(&doc, path) orelse return error.UnknownArchitecture;
    var report = Report{ .family = which.family, .model_type = which.model_type, .architecture = metaString(&doc, "general.architecture") orelse "", .tensors = doc.tensors.len };
    if (metaUint(&doc, "deepseek.lecore.bits") orelse metaUint(&doc, "lecore.bits")) |bits| {
        if (bits > 16) return error.BadLecoreBits;
        report.lecore_bits = @intCast(bits);
    }
    for (doc.tensors) |t| {
        if (dense(t.kind) and t.rank >= 2 and !has(t.name, "codebook")) return error.FullPrecision;
        if (has(t.name, "ffn_gate_inp") or has(t.name, ".router")) report.router = true;
        if (has(t.name, "_exps") or has(t.name, "experts")) report.experts = true;
        if (has(t.name, "shexp") or has(t.name, "shared_expert")) report.shared_expert = true;
        if (has(t.name, "codebook")) {
            const n = codebookEntries(t);
            if (n > report.codebook_entries) report.codebook_entries = n;
        }
        if (t.kind == .vq_blob or has(t.name, "ffn_exps_vq.blob")) {
            const sum = lecore.summarize(t.bytes) catch return error.BadLecoreCodebook;
            report.quantized += 1;
            if (sum.codewords > report.codebook_entries) report.codebook_entries = sum.codewords;
            if (report.lecore_bits == 0) report.lecore_bits = sum.bits;
        }
        if (t.kind == .q5_k) report.q5k = true;
        if (t.kind == .q6_k) report.q6k = true;
        if (quantized(t.kind)) {
            try decodeOne(t);
            report.quantized += 1;
        }
    }
    if (report.quantized == 0 and report.codebook_entries == 0) return error.FullPrecision;
    if (report.family == .qwen4 and report.experts and (!report.router or !report.shared_expert)) return error.Qwen4MoeIncomplete;
    if (report.lecore_bits == 11 and report.codebook_entries != 2048) return error.BadLecoreCodebook;
    if (report.lecore_bits != 0 and report.lecore_bits != 11 and report.codebook_entries != (@as(usize, 1) << @intCast(report.lecore_bits))) return error.BadLecoreCodebook;
    return .{ .doc = doc, .report = report };
}

pub fn isGgufPath(path: []const u8) bool {
    return path.len >= 5 and std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
}

const Fix = @import("gguf_test_fixture.zig").Fixture;

fn one(arch: []const u8, extra_key: ?[]const u8, extra: ?g.Value) !Fix {
    var f = Fix.init(3, if (extra_key == null) 1 else 2);
    f.kv("general.architecture", .{ .string = arch });
    if (extra_key) |key| f.kv(key, extra.?);
    f.tensor("token_embd.weight", &.{256}, .q6_k, 0);
    f.tensor("output.weight", &.{32}, .iq4_nl, 224);
    f.tensor("output_norm.weight", &.{4}, .f32, 256);
    const header = f.len;
    f.finish(32, 288);
    const data = std.mem.alignForward(usize, header, 32);
    std.mem.writeInt(u16, f.bytes[data + 208 ..][0..2], 0x3c00, .little);
    f.bytes[data + 192] = 1;
    std.mem.writeInt(u16, f.bytes[data + 224 ..][0..2], 0x3c00, .little);
    return f;
}

test "a qwen35 Q6_K and IQ4_NL file loads and a full-precision matrix does not" {
    const a = std.testing.allocator;
    var f = try one("qwen35", null, null);
    var load = try admit(a, f.slice(), "Qwen3.5-9B-Ablit.gguf");
    defer load.deinit();
    try std.testing.expectEqual(Family.qwen3_5, load.report.family);
    try std.testing.expectEqualStrings("qwen3_5", load.report.model_type);
    try std.testing.expect(load.report.quantized == 2);
    var matrix = Fix.init(1, 1);
    matrix.kv("general.architecture", .{ .string = "qwen35" });
    matrix.tensor("token_embd.weight", &.{ 2, 2 }, .f32, 0);
    matrix.finish(32, 16);
    try std.testing.expectError(error.FullPrecision, admit(a, matrix.slice(), "dense.gguf"));
}

test "inkling, qwen4 moe and a short vq11 codebook are admitted or refused by name" {
    const a = std.testing.allocator;
    var ink = try one("llama", null, null);
    var loaded = try admit(a, ink.slice(), "Huihui-Inkling-2-Mini-abliterated-IQ4_NL.gguf");
    defer loaded.deinit();
    try std.testing.expectEqual(Family.inkling2, loaded.report.family);
    try std.testing.expectEqualStrings("inkling2_loop", loaded.report.model_type);
    var moe = Fix.init(4, 1);
    moe.kv("general.architecture", .{ .string = "qwen4moe" });
    moe.tensor("blk.0.ffn_gate_inp.weight", &.{256}, .q6_k, 0);
    moe.tensor("blk.0.ffn_down_exps.weight", &.{32}, .iq4_nl, 224);
    moe.tensor("blk.0.ffn_down_shexp.weight", &.{32}, .iq4_nl, 256);
    moe.tensor("output_norm.weight", &.{4}, .f32, 288);
    const header = moe.len;
    moe.finish(32, 320);
    const data = std.mem.alignForward(usize, header, 32);
    std.mem.writeInt(u16, moe.bytes[data + 208 ..][0..2], 0x3c00, .little);
    moe.bytes[data + 192] = 1;
    std.mem.writeInt(u16, moe.bytes[data + 224 ..][0..2], 0x3c00, .little);
    std.mem.writeInt(u16, moe.bytes[data + 256 ..][0..2], 0x3c00, .little);
    var q4 = try admit(a, moe.slice(), "Qwen4-35B-A3B.gguf");
    defer q4.deinit();
    try std.testing.expect(q4.report.router and q4.report.experts and q4.report.shared_expert);
    try std.testing.expectEqualStrings("qwen4_exp", q4.report.model_type);
    var book = Fix.init(1, 2);
    book.kv("general.architecture", .{ .string = "deepseek_v41" });
    book.kv("deepseek.lecore.bits", .{ .uint32 = 11 });
    book.tensor("blk.0.ffn_down_exps.codebook", &.{4}, .f32, 0);
    book.finish(32, 16);
    try std.testing.expectError(error.BadLecoreCodebook, admit(a, book.slice(), "ds41.gguf"));
}

test "a Q4_K_M-style Q5_K tensor decodes on the GGUF load path" {
    const a = std.testing.allocator;
    var f = Fix.init(1, 1);
    f.kv("general.architecture", .{ .string = "qwen35" });
    f.tensor("blk.0.ffn_down.weight", &.{256}, .q5_k, 0);
    const header = f.len;
    f.finish(32, 176);
    const data = std.mem.alignForward(usize, header, 32);
    std.mem.writeInt(u16, f.bytes[data..][0..2], 0x3c00, .little);
    std.mem.writeInt(u16, f.bytes[data + 2 ..][0..2], 0, .little);
    f.bytes[data + 4] = 1;
    f.bytes[data + 48] = 0x03;
    var load = try admit(a, f.slice(), "qwen35-q4km.gguf");
    defer load.deinit();
    try std.testing.expectEqual(Family.qwen3_5, load.report.family);
    try std.testing.expect(load.report.quantized == 1 and load.report.q5k);
}

test "a DQVL v2 expert blob is a codebook, not only a size check" {
    const a = std.testing.allocator;
    var blob: std.ArrayList(u8) = .empty;
    defer blob.deinit(a);
    const w = struct {
        fn u(b: *std.ArrayList(u8), gpa: std.mem.Allocator, comptime T: type, v: T) !void {
            var tmp: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &tmp, v, .little);
            try b.appendSlice(gpa, &tmp);
        }
    };
    try w.u(&blob, a, u32, lecore.magic_blob);
    try w.u(&blob, a, u32, 2);
    try w.u(&blob, a, u32, 0);
    try w.u(&blob, a, u32, 1);
    const slot_at = blob.items.len;
    try w.u(&blob, a, u64, 0);
    try w.u(&blob, a, u64, 0);
    try w.u(&blob, a, u64, 0);
    const pay: u64 = blob.items.len;
    std.mem.writeInt(u64, blob.items[slot_at..][0..8], pay, .little);
    try w.u(&blob, a, u32, lecore.magic_v2);
    try w.u(&blob, a, u16, 8);
    try w.u(&blob, a, u16, 4);
    try w.u(&blob, a, u32, 1);
    try w.u(&blob, a, u32, 8);
    for (0..32) |_| try w.u(&blob, a, u16, 0);
    try w.u(&blob, a, u16, 0x3c00);
    try w.u(&blob, a, u16, 1);
    try w.u(&blob, a, u8, 0);
    var f = Fix.init(1, 2);
    f.kv("general.architecture", .{ .string = "deepseek" });
    f.kv("deepseek.lecore.bits", .{ .uint32 = 2 });
    const n: u64 = blob.items.len;
    f.tensor("blk.0.ffn_exps_vq.blob", &.{n}, .vq_blob, 0);
    const header = f.len;
    f.finish(32, blob.items.len);
    const data = std.mem.alignForward(usize, header, 32);
    @memcpy(f.bytes[data..][0..blob.items.len], blob.items);
    var load = try admit(a, f.slice(), "ds41-vq.gguf");
    defer load.deinit();
    try std.testing.expectEqual(Family.deepseek_v41, load.report.family);
    try std.testing.expectEqual(@as(usize, 4), load.report.codebook_entries);
    try std.testing.expectEqual(@as(u8, 2), load.report.lecore_bits);
    var row: [8]f32 = undefined;
    _ = try lecore.dequant(blob.items, 0, .gate, 1, 8, &row);
}
