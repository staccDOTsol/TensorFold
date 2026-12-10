
const std=@import("std");
const Key=@import("ds41_seq_index_score.zig").PackedKey;
pub const Row=extern struct{ codes:[256]u8, scales:[32]u8 };
comptime{if(@sizeOf(Row)!=288)@compileError("DS4.1 compressed K/V geometry");}
pub const Region=struct{
    a:std.mem.Allocator,
    ratio:usize,
    rows:[]Row,
    index:[]Key,
    len:usize=0,
    pub fn init(a:std.mem.Allocator,context:usize,ratio:usize) !Region{
        if(context==0 or context>1_048_576 or (ratio!=1 and ratio!=2))return error.BadContextGeometry;
        const n=context/ratio;
        const r=try a.alloc(Row,n);errdefer a.free(r);
        return .{.a=a,.ratio=ratio,.rows=r,.index=try a.alloc(Key,n)};
    }
    pub fn deinit(r:*Region) void{
        r.a.free(r.index);r.a.free(r.rows);r.*=undefined;
    }
    pub fn append(r:*Region,at:usize,row:Row,key:Key) !void{
        if(at==std.math.maxInt(usize) or (at+1)%r.ratio!=0 or r.len>=r.rows.len or (at+1)/r.ratio!=r.len+1)return error.NonconsecutiveGroup;
        for(key.scales)|s|if(s==255)return error.InvalidIndexScale;
        r.rows[r.len]=row;r.index[r.len]=key;r.len+=1;
    }
    pub fn visible(r:*const Region,at:usize) !usize{
        if(at==std.math.maxInt(usize))return error.BadContextGeometry;
        const n=(at+1)/r.ratio;
        if(n>r.len)return error.IncompleteGroupProjection;
        return n;
    }
    pub fn gather(r:*const Region,at:usize,selected:[]const i32,out:[]Row) !usize{
        const n=try r.visible(at);
        if(out.len<selected.len or selected.len>512)return error.BadSelectionLength;
        var last:i32=-1;
        var count:usize=0;
        for(selected)|i|{
            if(i<0)break;
            if(i<=last or i>=n)return error.InvalidSelection;
            out[count]=r.rows[@intCast(i)];
            last=i;count+=1;
        }
        for(selected[count..])|id|if(id != -1)return error.InvalidSelection;
        return count;
    }
};
test "real-sized compressed region is bounded and enforces publication and visibility"{
    const a=std.testing.allocator;
    var r=try Region.init(a,64_000,2);defer r.deinit();
    try std.testing.expectEqual(@as(usize,32_000),r.rows.len);
    try std.testing.expectEqual(@as(usize,11_392_000),r.rows.len*(@sizeOf(Row)+@sizeOf(Key)));
    const key:Key=.{.codes=@splat(0),.scales=@splat(127)};
    const row:Row=.{.codes=@splat(67),.scales=@splat(127)};
    try std.testing.expectError(error.NonconsecutiveGroup,r.append(0,row,key));
    try std.testing.expectEqual(@as(usize,0),try r.visible(0));
    try std.testing.expectError(error.IncompleteGroupProjection,r.visible(1));
    for(0..32_000)|n|try r.append(2*n+1,row,key);
    try std.testing.expectError(error.NonconsecutiveGroup,r.append(64_001,row,key));
    var out:[3]Row=undefined;
    try std.testing.expectEqual(@as(usize,2),try r.gather(63_999,&.{0,31_999,-1},&out));
    try std.testing.expectEqual(@as(u8,67),out[1].codes[255]);
    try std.testing.expectError(error.InvalidSelection,r.gather(63_997,&.{31_999},&out));
    try std.testing.expectError(error.InvalidSelection,r.gather(63_999,&.{31_999,-1,31_999},&out));
}
