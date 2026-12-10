//! File-backed handoff from DS4.1 HIP router IDs to exact VQ projection bytes.
//! This module does not pick experts, hold the whole bank, upload data, or run math.
const std = @import("std");
const vq = @import("vq_v2.zig");

pub const max_projection_bytes: usize = 2_070_544;
pub const header_bytes: usize = 16 + 384 * 3 * 8;
pub const Reader = struct {
    f: std.Io.File,
    io: std.Io,
    bank_base: u64,
    plan: [6]vq.ExpertRead,

    pub fn init(f: std.Io.File, io: std.Io, file_len: u64, bank_base: u64, bank_len: usize, layer: u32, picks: [6]u16) !Reader {
        if (bank_base > file_len or bank_len > file_len - bank_base) return error.TruncatedBank;
        var h: [header_bytes]u8 = undefined;
        if (try f.readPositionalAll(io, &h, bank_base) != h.len) return error.TruncatedBank;
        return .{
            .f = f,
            .io = io,
            .bank_base = bank_base,
            .plan = try vq.backboneReadPlan(&h, bank_len, bank_len, layer, picks),
        };
    }

    /// Borrow caller-owned scratch. The result is valid until the next write to it.
    /// Callers can upload each returned projection without loading adjacent weights.
    pub fn readProjection(self: *const Reader, route_index: usize, projection: vq.Projection, scratch: []u8) ![]const u8 {
        if (route_index >= self.plan.len) return error.InvalidRoute;
        const win = self.plan[route_index].windows[@backingInt(projection)];
        if (scratch.len < win.bytes) return error.ProjectionScratchTooSmall;
        const payload = scratch[0..win.bytes];
        const at = try std.math.add(u64, self.bank_base, win.offset);
        if (try self.f.readPositionalAll(self.io, payload, at) != payload.len) return error.TruncatedProjection;
        const m = try vq.Matrix.parse(payload);
        const down = projection == .down;
        if (m.end != payload.len or m.dim != 8 or m.nc != 2048 or m.width != 11 or
            m.rows != (if (down) @as(usize, 5120) else 2304) or
            m.cols != (if (down) @as(usize, 2304) else 5120))
            return error.UnexpectedProjection;
        return payload;
    }
};
