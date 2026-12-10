const std=@import("std");
pub const rows:u64=384016682;
pub const file_bytes:u64=101537926640;
const pinned="9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd";
const Descriptor=struct{dtype:[]const u8,shape:[2]u64,data_offsets:[2]u64};
const Shape=struct{key:[]const u8,dtype:[]const u8,n:u64,width:u64,bytes:u64};
const shapes=[_]Shape{
    .{.key="embed.weight",.dtype="F8_E4M3",.n=rows,.width=256,.bytes=rows*256},
    .{.key="embed.scale",.dtype="F8_E8M0",.n=rows,.width=8,.bytes=rows*8},
    .{.key="q_weight",.dtype="BF16",.n=4,.width=5120,.bytes=40960},
    .{.key="k_weight",.dtype="BF16",.n=4,.width=5120,.bytes=40960},
    .{.key="wkv.weight",.dtype="F8_E4M3",.n=25600,.width=6144,.bytes=157286400},
    .{.key="wkv.scale",.dtype="F8_E8M0",.n=800,.width=192,.bytes=153600},
};
pub const Raw=struct{weight:[256]u8,scale:[8]u8};
pub const Table=struct{
    file:std.Io.File,io:std.Io,offsets:[6]u64,
    pub fn load(file:std.Io.File,io:std.Io,a:std.mem.Allocator,receipt:[]const u8) !Table {
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8,receipt," \r\n\t"),pinned)) return error.WrongReceipt;
        if (try file.length(io)!=file_bytes) return error.WrongFileSize;
        var p:[8]u8=undefined;
        try exact(file,io,&p,0);
        if (std.mem.readInt(u64,&p,.little)!=664) return error.WrongHeader;
        var h:[664]u8=undefined;
        try exact(file,io,&h,8);
        const decoded=try std.json.parseFromSlice(std.json.Value,a,&h,.{});
        defer decoded.deinit();
        if (decoded.value!=.object or decoded.value.object.count()!=shapes.len) return error.WrongHeader;
        var out:Table=.{.file=file,.io=io,.offsets=undefined};
        var offset:u64=0;
        for(shapes,0..) |spec,i| {
            var key:[64]u8=undefined;
            const k=try std.fmt.bufPrint(&key,"layers.14.engram.{s}",.{spec.key});
            const v=decoded.value.object.get(k) orelse return error.MissingTensor;
            const d=try std.json.parseFromValue(Descriptor,a,v,.{});
            defer d.deinit();
            if(!std.mem.eql(u8,d.value.dtype,spec.dtype) or d.value.shape[0]!=spec.n or d.value.shape[1]!=spec.width or
               d.value.data_offsets[0]!=offset or d.value.data_offsets[1]!=offset+spec.bytes) return error.WrongTensor;
            out.offsets[i]=672+offset;
            offset+=spec.bytes;
        }
        if(672+offset!=file_bytes) return error.WrongTensor;
        return out;
    }
    pub fn row(t:Table,id:u64) !Raw {
        if(id>=rows) return error.RowOutsideShard;
        var b:Raw=undefined;
        try exact(t.file,t.io,&b.weight,t.offsets[0]+id*256);
        try exact(t.file,t.io,&b.scale,t.offsets[1]+id*8);
        return b;
    }
};
fn exact(f:std.Io.File,io:std.Io,out:[]u8,p:u64) !void {
    if (try f.readPositionalAll(io,out,p)!=out.len) return error.TruncatedShard;
}
pub fn main(init:std.process.Init) !void {
    const a=init.arena.allocator();
    const io=init.io;
    const args=try init.minimal.args.toSlice(a);
    if(args.len!=3) return error.ExpectedExactShardAndReceipt;
    const cwd=std.Io.Dir.cwd();
    const receipt=try cwd.readFileAlloc(io,args[2],a,.limited(256));
    const f=try cwd.openFile(io,args[1],.{.allow_directory=false});
    defer f.close(io);
    const t=try Table.load(f,io,a,receipt);
    const ids=[_]u64{0,1,489746,192008341,384016681};
    const expected=[_][]const u8{
        "6d3845f5fba53fa1f9140b7bd0df9a678c18eb3268ee682c861266cbd0a00891",
        "1f4e1b3f348850974f0e49a96ea44d65c105c3202816b09c2f2717cc7fee5959",
        "6599bf94447ece8e87f3452b8a38f135b21500266710d86e4d0e7aedf6bb3967",
        "213748bcf588d90bcbbfc38465184252a235c6a7f095f74733ebc151d4bfcaca",
        "1b7f6a576cf153f495f58104c542af300fd4757e21a9f62a14a0c2dab4cae122",
    };
    for(ids,expected) |id,want|{
        const b=try t.row(id);
        var h=std.crypto.hash.sha2.Sha256.init(.{});
        h.update(&b.weight); h.update(&b.scale);
        const hex=std.fmt.bytesToHex(h.finalResult(),.lower);
        if(!std.mem.eql(u8,&hex,want)) return error.RowParityMismatch;
    }
    if(t.row(rows)) |_| return error.InvalidRowAccepted else |e| if(e!=error.RowOutsideShard) return e;
    if(Table.load(f,io,a,"wrong")) |_| return error.BadReceiptAccepted else |e| if(e!=error.WrongReceipt) return e;
    std.debug.print("PASS: exact layer 14 shard, 6 descriptors, 5 raw rows, out-of-range and bad receipt rejected. Bounded positional reads; no network or packed duplicate.\n",.{});
}
