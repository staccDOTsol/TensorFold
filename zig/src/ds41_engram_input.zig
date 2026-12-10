const std=@import("std");
const eh=@import("families/deepseek_v41/engram_hash.zig");
const Reader=@import("families/deepseek_v41/engram_segments.zig").Reader;
const Table=@import("families/deepseek_v41/engram_safetensor_rows.zig").Table;
pub const Paths=struct{parts:[]const u8,receipt:[]const u8,map:[]const u8};
pub const History=eh.History; pub fn readToken(p:Paths,io:std.Io,a:std.mem.Allocator,layer:usize,history:*History,token:u32)![6144]u16 {
    const cwd=std.Io.Dir.cwd();
    if(layer==14){
        const t=@import("families/deepseek_v41/engram_vendor_flat.zig");
        const er=@import("families/deepseek_v41/engram_rows.zig");
        const file_path="C:\\models\\ds41\\deepseek-engram\\model-00048-of-00048.safetensors";
        const file=try cwd.openFile(io,file_path,.{.allow_directory=false});defer file.close(io);
        const pin=try cwd.readFileAlloc(io,file_path++".verified",a,.limited(256));defer a.free(pin);
        const blob=try cwd.readFileAlloc(io,p.map,a,.limited(1<<20));defer a.free(blob);
        const map=try eh.TokenMap.parse(blob);
        const table=try t.Table.load(file,io,a,pin);
        
        var ids:[1][eh.columns]u32=undefined;
        try eh.hashChunk(history,map,eh.layers[1],&.{token},null,&ids);
        var out:[6144]u16=undefined;
        for(ids[0],0..)|id,i|{
            const raw=try table.row(id);
            for(out[i*256..][0..256],0..)|*v,j|v.*=er.bf16(er.e4m3(raw.weight[j])*er.scale(raw.scale[j/32]));
        }
        return out;
    }
    if(layer!=1)return error.UnsupportedEngramLayer;
    const dir=try cwd.openDir(io,p.parts,.{.follow_symlinks=false});defer dir.close(io);
    const receipt=try cwd.readFileAlloc(io,p.receipt,a,.limited(4096));defer a.free(receipt);
    const blob=try cwd.readFileAlloc(io,p.map,a,.limited(1<<20));defer a.free(blob);
    var seg=try Reader.openShard47(io,dir,a,receipt);defer seg.close();
    const table=try Table.load(&seg,a);
    const map=try eh.TokenMap.parse(blob);
    
    var ids:[1][eh.columns]u32=undefined;
    try eh.hashChunk(history,map,eh.layers[0],&.{token},null,&ids);
    var out:[6144]u16=undefined;
    for(ids[0],0..)|id,j| try table.row(id,out[j*256..][0..256]);
    return out;
}
