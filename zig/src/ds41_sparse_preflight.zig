//! Read-only exact DS4.1 checkpoint preflight for TensorFold's sparse HIP reader.
//! No GPU work, whole-file mapping, inference, or Engram verification.
const std = @import("std");
const gguf = @import("core/gguf.zig");
const vq = @import("families/deepseek_v41/vq_v2.zig");
const sparse = @import("families/deepseek_v41/vq_sparse_reader.zig");

const checkpoint_bytes = 103_425_694_816;
const num_layers = 40;
const bank_header_bytes = 16 + 384 * 3 * 8;
const matrix_header_bytes = 16;

fn readExact(file: std.Io.File, io: std.Io, bytes: []u8, off: u64) !void {
    if (try file.readPositionalAll(io, bytes, off) != bytes.len) return error.TruncatedInput;
}

fn checkMatrixHeader(h: *const [matrix_header_bytes]u8, bytes: usize, down: bool) !void {
    const rows: usize = if (down) 5120 else 2304;
    const cols: usize = if (down) 2304 else 5120;
    if (!std.mem.eql(u8, h[0..4], "DQVQ") or
        std.mem.readInt(u16, h[4..6], .little) != 8 or
        std.mem.readInt(u16, h[6..8], .little) != 2048 or
        std.mem.readInt(u32, h[8..12], .little) != rows or
        std.mem.readInt(u32, h[12..16], .little) != cols or
        bytes != matrix_header_bytes + 2048 * 8 * 2 + rows * 2 + rows * (cols / 8) * 11 / 8)
        return error.UnexpectedProjection;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 2 or argv.len > 3) return error.ExpectedExactCheckpointPath;
    const payloads = argv.len == 3 and std.mem.eql(u8, argv[2], "--payloads");
    if (argv.len == 3 and !payloads) return error.UnknownOption;
    const f = try std.Io.Dir.cwd().openFile(io, argv[1], .{});
    defer f.close(io);
    const len = try f.length(io);
    if (len != checkpoint_bytes) return error.UnexpectedCheckpointLength;
    const bytes = try a.alloc(u8, 5 << 20);
    defer a.free(bytes);
    try readExact(f, io, bytes, 0);
    var d = try gguf.Document.parseDeepseek4Index(a, bytes, len, .{ .tensors = 1024, .metadata_entries = 256 });
    defer d.deinit();
    if (d.tensors.len != 1000 or (try (d.get("deepseek4.block_count") orelse return error.MissingMetadata).unsigned()) != num_layers)
        return error.UnexpectedModel;
    var h: [bank_header_bytes]u8 = undefined;
    var mh: [matrix_header_bytes]u8 = undefined;
    var verified_headers: usize = 0;
    const staging = try a.alloc(u8, if (payloads) sparse.max_projection_bytes else 0);
    defer a.free(staging);
    for (0..num_layers) |layer| {
        var key: [96]u8 = undefined;
        const bank = d.getTensor(try std.fmt.bufPrint(&key, "blk.{d}.ffn_exps_vq.blob", .{layer})) orelse return error.MissingExpertBank;
        if (bank.kind != .ds41_vq_blob) return error.UnexpectedTensorKind;
        const offset = d.data_offset + bank.offset;
        try readExact(f, io, &h, offset);
        // Every layer tests beginning, end and rotating interior routes. The
        // planner checks all 1,152 projection offsets in each visited bank.
        const picks = [6]u16{ 0, 383, @intCast(1 + layer), @intCast(70 + layer), @intCast(150 + layer), @intCast(300 + layer) };
        const plan = try vq.backboneReadPlan(&h, bank.len, @intCast(len - offset), @intCast(layer), picks);
        if (payloads and (layer == 0 or layer == num_layers - 1)) {
            const reader = try sparse.Reader.init(f, io, len, offset, bank.len, @intCast(layer), picks);
            if (sparse.Reader.init(f, io, offset + bank.len - 1, offset, bank.len, @intCast(layer), picks)) |_| return error.AcceptedTruncatedBank else |e| if (e != error.TruncatedBank) return e;
            if (reader.readProjection(0, .gate, staging[0..8])) |_| return error.AcceptedShortScratch else |e| if (e != error.ProjectionScratchTooSmall) return e;
            if (reader.readProjection(6, .gate, staging)) |_| return error.AcceptedOutOfRangeRoute else |e| if (e != error.InvalidRoute) return e;
            var sha = std.crypto.hash.sha2.Sha256.init(.{});
            var total: usize = 0;
            for (0..picks.len) |i| {
                for ([_]vq.Projection{ .gate, .up, .down }) |projection| {
                    const payload = try reader.readProjection(i, projection, staging);
                    sha.update(payload);
                    total += payload.len;
                }
            }
            const digest = sha.finalResult();
            const expected_hex = std.fmt.bytesToHex(digest, .lower);
            std.debug.print("PASS sparse VQ: layer {d}, 18 matrices, {d} bytes cumulative, {d} bytes scratch, SHA-256 {s}\n", .{ layer, total, staging.len, &expected_hex });
        }
        for (plan, picks) |expert, expected| {
            if (expert.id != expected) return error.RouteOrderChanged;
            for (expert.windows, 0..) |w, projection| {
                try readExact(f, io, &mh, offset + w.offset);
                try checkMatrixHeader(&mh, w.bytes, projection == 2);
                verified_headers += 1;
            }
        }
    }
    std.debug.print("PASS: exact-length DS4.1 checkpoint, {d} backbone layers, {d} expert offsets checked, {d} matrix headers sampled. No inference or Engram claims.\n", .{ num_layers, num_layers * 384 * 3, verified_headers });
}
