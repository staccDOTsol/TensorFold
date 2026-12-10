//! DS4.1 checkpoint-index probe. Reads only the first 5 MiB, not model weights.
const std = @import("std");
const gguf = @import("core/gguf.zig");
const vq = @import("families/deepseek_v41/vq_v2.zig");
const full_bytes = 103_425_694_816;

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedCheckpointPath;
    const f = try std.Io.Dir.cwd().openFile(io, args[1], .{});
    defer f.close(io);
    const file_len = try f.length(io);
    const b = try a.alloc(u8, 5 << 20);
    defer a.free(b);
    if (try f.readPositionalAll(io, b, 0) != b.len) return error.TruncatedInput;
    const limits: gguf.Limits = .{ .tensors = 1024, .metadata_entries = 256 };
    var d = try gguf.Document.parseDeepseek4Index(a, b, full_bytes, limits);
    defer d.deinit();
    if (d.tensors.len != 1000 or (try (d.get("deepseek4.block_count") orelse return error.MissingMetadata).unsigned()) != 40)
        return error.UnexpectedModel;
    var banks: usize = 0;
    var engrams: usize = 0;
    for (d.tensors) |t| switch (t.kind) {
        .ds41_vq_blob => banks += 1,
        .ds41_fp8_32x32 => engrams += 1,
        else => {},
    };
    if (banks != 43 or engrams != 2) return error.UnexpectedModel;
    for (0..40) |i| {
        var key: [96]u8 = undefined;
        const gate = d.getTensor(try std.fmt.bufPrint(&key, "blk.{d}.ffn_gate_inp.weight", .{i})) orelse return error.MissingGate;
        const bias = d.getTensor(try std.fmt.bufPrint(&key, "blk.{d}.exp_probs_b.bias", .{i})) orelse return error.MissingBias;
        const expert = d.getTensor(try std.fmt.bufPrint(&key, "blk.{d}.ffn_exps_vq.blob", .{i})) orelse return error.MissingExpertBank;
        if (gate.kind != .bf16 or gate.rank != 2 or gate.shape[0] != 5120 or gate.shape[1] != 384 or
            bias.kind != .f32 or bias.rank != 1 or bias.shape[0] != 384 or expert.kind != .ds41_vq_blob)
            return error.UnexpectedLayer;
    }
    const expert = d.getTensor("blk.0.ffn_exps_vq.blob") orelse return error.MissingExpertBank;
    const off = d.data_offset + expert.offset;
    if (file_len < off) return error.TruncatedInput;
    var hdr: [9232]u8 = undefined;
    if (try f.readPositionalAll(io, &hdr, off) != hdr.len) return error.TruncatedInput;
    const p = try vq.backboneReadPlan(&hdr, expert.len, @intCast(file_len - off), 0, .{ 16, 4, 102, 27, 44, 79 });
    if (p[0].id != 16 or p[0].windows[0].bytes != 2064912) return error.BadSparsePlan;
    if (file_len < off + expert.len) {
        if (vq.backboneReadPlan(&hdr, expert.len, @intCast(file_len - off), 0, .{ 16, 4, 383, 27, 44, 79 })) |_| {
            return error.ExpectedUnavailableExpert;
        } else |err| if (err != error.Truncated) return err;
    }
    if (gguf.Document.parse(a, b, limits)) |wrong| {
        var g = wrong;
        g.deinit();
        return error.GenericParserMustRefuseVendorTypes;
    } else |err| if (err != error.UnsupportedTensorType) return err;
    std.debug.print("PASS DS4.1 index: {d} tensors, 40 text layer gates/biases, {d} expert banks, {d} FP8 Engram matrices; layer 0 file offset {d}; 18 sparse windows planned. Generic GGUF parser still refuses.\n", .{ d.tensors.len, banks, engrams, off });
}
