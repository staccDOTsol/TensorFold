//! Layer 1 Engram embedding rows from exact vendor Safetensors shard 47.
const std = @import("std");
const segment = @import("engram_segments.zig");
const quant = @import("engram_rows.zig");

pub const count: u64 = 384006168;
const Descriptor = struct { dtype: []const u8, shape: [2]u64, data_offsets: [2]u64 };
pub const Raw = struct { weight: [256]u8, scale: [8]u8 };

pub const Table = struct {
    reader: *const segment.Reader,
    weight: u64,
    scale: u64,

    pub fn load(reader: *const segment.Reader, a: std.mem.Allocator) !Table {
        var prefix: [8]u8 = undefined;
        try reader.readExact(&prefix, 0);
        const n = std.mem.readInt(u64, &prefix, .little);
        var buf: [4096]u8 = undefined;
        if (n != 656) return error.WrongTensorHeader;
        const data = n + 8;
        const header = buf[0..@intCast(n)];
        try reader.readExact(header, 8);
        const json = try std.json.parseFromSlice(std.json.Value, a, header, .{});
        defer json.deinit();
        if (json.value != .object) return error.WrongTensorHeader;
        const w = try descriptor(a, json.value, "layers.1.engram.embed.weight", "F8_E4M3", 256, 0);
        const s = try descriptor(a, json.value, "layers.1.engram.embed.scale", "F8_E8M0", 8, w.data_offsets[1]);
        if (s.data_offsets[1] > reader.bytes - data) return error.WrongTensorHeader;
        return .{ .reader = reader, .weight = data + w.data_offsets[0], .scale = data + s.data_offsets[0] };
    }

    fn descriptor(a: std.mem.Allocator, j: std.json.Value, name: []const u8, dtype: []const u8, stride: u64, start: u64) !Descriptor {
        const obj = j.object.get(name) orelse return error.TensorMissing;
        const d = try std.json.parseFromValue(Descriptor, a, obj, .{});
        defer d.deinit();
        if (!std.mem.eql(u8, d.value.dtype, dtype) or d.value.shape[0] != count or d.value.shape[1] != stride or
            d.value.data_offsets[0] != start or d.value.data_offsets[1] != start + count * stride) return error.WrongTensorDescriptor;
        return .{ .dtype = dtype, .shape = d.value.shape, .data_offsets = d.value.data_offsets };
    }

    pub fn raw(t: Table, id: u64) !Raw {
        if (id >= count) return error.EngramRowOutsideShard;
        var result: Raw = undefined;
        try t.reader.readExact(&result.weight, t.weight + id * 256);
        try t.reader.readExact(&result.scale, t.scale + id * 8);
        return result;
    }

    pub fn row(t: Table, id: u64, out: *[256]u16) !void {
        const data = try t.raw(id);
        for (out, 0..) |*v, j| v.* = quant.bf16(quant.e4m3(data.weight[j]) * quant.scale(data.scale[j / 32]));
    }
};

test "reject incorrect tensor dtype, shape and data extent" {
    const a = std.testing.allocator;
    const json = try std.json.parseFromSlice(std.json.Value, a,
        \\{"tensor":{"dtype":"F8_E8M0","shape":[384006168,8],"data_offsets":[98305579008,101377628352]}}
    , .{});
    defer json.deinit();
    _ = try Table.descriptor(a, json.value, "tensor", "F8_E8M0", 8, 98305579008);
    try std.testing.expectError(error.TensorMissing, Table.descriptor(a, json.value, "other", "F8_E8M0", 8, 98305579008));
    try std.testing.expectError(error.WrongTensorDescriptor, Table.descriptor(a, json.value, "tensor", "F8_E4M3", 8, 98305579008));
    try std.testing.expectError(error.WrongTensorDescriptor, Table.descriptor(a, json.value, "tensor", "F8_E8M0", 256, 98305579008));
    try std.testing.expectError(error.WrongTensorDescriptor, Table.descriptor(a, json.value, "tensor", "F8_E8M0", 8, 0));
}
