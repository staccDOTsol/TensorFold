//! GGUF tensor dimensions are stored with the contiguous dimension first; blocks may not cross its row boundary.
const std = @import("std");
const meta = @import("gguf_value.zig");
pub const Kind = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq4_nl = 20,
    iq3_s = 21,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    bf16 = 30,
    mxfp4 = 39,
    /// Lecore DQVL expert blob. One value is one stored byte; the container, not a ggml block, is the layout.
    vq_blob = 42,
    /// ggml type 44. Treated as one byte per value until a file shows it is FP8.
    fp8_byte = 44,

    pub fn block(k: Kind) struct { values: usize, bytes: usize } {
        return switch (k) {
            .f32, .i32 => .{ .values = 1, .bytes = 4 },
            .f16, .bf16, .i16 => .{ .values = 1, .bytes = 2 },
            .i8 => .{ .values = 1, .bytes = 1 },
            .i64, .f64 => .{ .values = 1, .bytes = 8 },
            .q4_0 => .{ .values = 32, .bytes = 18 },
            .q4_1 => .{ .values = 32, .bytes = 20 },
            .q5_0 => .{ .values = 32, .bytes = 22 },
            .q5_1 => .{ .values = 32, .bytes = 24 },
            .q8_0 => .{ .values = 32, .bytes = 34 },
            .q8_1 => .{ .values = 32, .bytes = 36 },
            .q2_k => .{ .values = 256, .bytes = 84 },
            .q3_k => .{ .values = 256, .bytes = 110 },
            .q4_k => .{ .values = 256, .bytes = 144 },
            .q5_k => .{ .values = 256, .bytes = 176 },
            .q6_k => .{ .values = 256, .bytes = 210 },
            .q8_k => .{ .values = 256, .bytes = 292 },
            .iq2_xxs => .{ .values = 256, .bytes = 66 },
            .iq2_xs => .{ .values = 256, .bytes = 74 },
            .iq3_xxs => .{ .values = 256, .bytes = 98 },
            .iq3_s => .{ .values = 256, .bytes = 110 },
            .iq4_nl => .{ .values = 32, .bytes = 18 },
            .iq4_xs => .{ .values = 256, .bytes = 136 },
            .mxfp4 => .{ .values = 32, .bytes = 17 },
            .vq_blob => .{ .values = 1, .bytes = 1 },
            // ggml type 44: 32x32-block FP8 (E4M3 codes with one UE8M0 scale per block).
            .fp8_byte => .{ .values = 1024, .bytes = 1025 },
        };
    }
};
pub const Tensor = struct {
    name: []const u8,
    kind: Kind,
    rank: u8,
    shape: [4]u64 = @splat(1),
    offset: usize,
    len: usize,
    bytes: []const u8 = &.{},

    /// Borrow one row of a matrix as a rank-one tensor. The original bytes must remain alive.
    pub fn row(t: Tensor, index: usize) error{InvalidTensorRow}!Tensor {
        // A zero-row matrix fails `index >= t.shape[1]` for every index, so `rows` below is never zero.
        if (t.rank != 2 or index >= t.shape[1] or t.bytes.len != t.len) return error.InvalidTensorRow;
        const width = std.math.cast(usize, t.shape[0]) orelse return error.InvalidTensorRow;
        const rows = std.math.cast(usize, t.shape[1]) orelse return error.InvalidTensorRow;
        const layout = t.kind.block();
        if (width == 0 or width % layout.values != 0) return error.InvalidTensorRow;
        const stride = std.math.mul(usize, width / layout.values, layout.bytes) catch return error.InvalidTensorRow;
        if (t.len / rows != stride or t.len % rows != 0) return error.InvalidTensorRow;

        const start = index * stride;
        var out = t;
        out.rank = 1;
        out.shape = .{ width, 1, 1, 1 };
        out.offset = std.math.add(usize, t.offset, start) catch return error.InvalidTensorRow;
        out.len = stride;
        out.bytes = t.bytes[start..][0..stride];
        return out;
    }

    pub fn read(c: *meta.Cursor) !Tensor {
        const name = try c.string();
        if (name.len == 0 or std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidTensorName;
        const rank = try c.int(u32);
        if (rank == 0 or rank > 4) return error.InvalidTensorRank;
        var out: Tensor = .{ .name = name, .kind = undefined, .rank = @intCast(rank), .offset = 0, .len = 0 };
        var n: u64 = 1;
        for (out.shape[0..rank]) |*dim| {
            dim.* = try c.int(u64);
            if (dim.* == 0) return error.ZeroTensorDimension;
            n = std.math.mul(u64, n, dim.*) catch return error.TensorShapeOverflow;
        }
        const kind = try c.int(u32);
        out.kind = std.enums.fromInt(Kind, kind) orelse {
            if (c.unsupported) |problem| problem.* = .{ .name = name, .kind = kind };
            return error.UnsupportedTensorType;
        };
        const layout = out.kind.block();
        if (out.shape[0] % layout.values != 0) return error.InvalidBlockShape;
        const bytes = std.math.mul(u64, n / layout.values, layout.bytes) catch return error.TensorShapeOverflow;
        out.len = std.math.cast(usize, bytes) orelse return error.TensorShapeOverflow;
        out.offset = std.math.cast(usize, try c.int(u64)) orelse return error.TensorOffsetOverflow;
        return out;
    }

    /// `read` with the DeepSeek-V4.1 checkpoint's extra kinds admitted: a rank-1 VQ expert blob and a
    /// rank-2 32x32-block FP8 matrix. Everything else is refused exactly as `read` refuses it.
    pub fn readFlavor(c: *meta.Cursor, ds41: bool) !Tensor {
        const name = try c.string();
        if (name.len == 0 or std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidTensorName;
        const rank = try c.int(u32);
        if (rank == 0 or rank > 4) return error.InvalidTensorRank;
        var out: Tensor = .{ .name = name, .kind = undefined, .rank = @intCast(rank), .offset = 0, .len = 0 };
        var n: u64 = 1;
        for (out.shape[0..rank]) |*dim| {
            dim.* = try c.int(u64);
            if (dim.* == 0) return error.ZeroTensorDimension;
            n = std.math.mul(u64, n, dim.*) catch return error.TensorShapeOverflow;
        }
        const kind = try c.int(u32);
        out.kind = std.enums.fromInt(Kind, kind) orelse {
            if (c.unsupported) |problem| problem.* = .{ .name = name, .kind = kind };
            return error.UnsupportedTensorType;
        };
        if (!ds41 and (out.kind == .vq_blob or out.kind == .fp8_byte)) {
            if (c.unsupported) |problem| problem.* = .{ .name = name, .kind = kind };
            return error.UnsupportedTensorType;
        }
        if (out.kind == .vq_blob and rank != 1) return error.InvalidBlockShape;
        if (out.kind == .fp8_byte and (rank != 2 or out.shape[0] % 32 != 0 or out.shape[1] % 32 != 0))
            return error.InvalidBlockShape;
        const layout = out.kind.block();
        if (out.shape[0] % layout.values != 0) return error.InvalidBlockShape;
        const bytes = std.math.mul(u64, n / layout.values, layout.bytes) catch return error.TensorShapeOverflow;
        out.len = std.math.cast(usize, bytes) orelse return error.TensorShapeOverflow;
        out.offset = std.math.cast(usize, try c.int(u64)) orelse return error.TensorOffsetOverflow;
        return out;
    }
};
