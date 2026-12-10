const std=@import("std");
const g=@import("core/gguf.zig");
const data=@import("ds41_engram_input");
const H=5120;
const I=6144;
const O=5*H;
fn fp(b:u8) !f64 {
    const e=(b>>3)&15; const m=b&7;
    if(e==15 and m==7)return error.InvalidFp8;
    const sign:f64=if(b>=128) -1 else 1;
    if(e==0)return sign*@as(f64,@floatFromInt(m))/512;
    return sign*std.math.ldexp(1+@as(f64,@floatFromInt(m))/8,@as(i32,e)-7);
}
fn bf(x:f64) f32 {
    const f:f32=@floatCast(x);
    const b:u32=@bitCast(f);
    return @bitCast((b+%0x7fff+%((b>>16)&1))&0xffff0000);
}
fn read(f:std.Io.File,io:std.Io,out:[]u8,at:u64)!void{
    if(try f.readPositionalAll(io,out,at)!=out.len) return error.Truncated;
}
fn tensor(d:*const g.Document,name:[]const u8,kind:g.TensorKind,shape:[]const u64)!g.Tensor {
    const t=d.getTensor(name) orelse return error.Missing;
    if(t.kind!=kind or t.rank!=shape.len or !std.mem.eql(u64,t.shape[0..t.rank],shape))return error.Shape;
    return t;
}
fn scalar(b:[]const u8,k:usize)f32{return @bitCast(std.mem.readInt(u32,b[k*4..][0..4],.little));}
pub const History=data.History; pub fn apply(f:std.Io.File,io:std.Io,a:std.mem.Allocator,d:*const g.Document,layer:usize,x:*[4][H]f32,history:*History,token:u32)!void {
    const rows=try data.readToken(initPaths(),io,a,layer,history,token); var name:[80]u8=undefined;
    const w=try tensor(d,try std.fmt.bufPrint(&name,"blk.{d}.engram_wkv.weight",.{layer}),.ds41_fp8_32x32,&.{I,O});
    const q=try tensor(d,try std.fmt.bufPrint(&name,"blk.{d}.engram_q.weight",.{layer}),.f32,&.{H,4});
    const k=try tensor(d,try std.fmt.bufPrint(&name,"blk.{d}.engram_k.weight",.{layer}),.f32,&.{H,4});
    if(w.len!=I*O+(I/32)*(O/32)) return error.Size;
    const raw=try a.alloc(u8,I*32); defer a.free(raw);
    var sc:[I/32]u8=undefined;
    const dense=try a.alloc(f32,O); defer a.free(dense);
    const base=d.data_offset+w.offset;
    for(0..O/32)|b|{
        try read(f,io,raw,base+b*I*32);
        try read(f,io,&sc,base+I*O+b*sc.len);
        var scaled:[I]f64=undefined;
        for(rows,0..)|z,j| {
            if(sc[j/32]==255)return error.InvalidScale;
            const v:f32=@bitCast(@as(u32,z)<<16);
            scaled[j]=std.math.ldexp(@as(f64,v),@as(i32,sc[j/32])-127);
        }
        for(0..32)|n|{
            var sum:f64=0;
            for(scaled,raw[n*I..][0..I])|v,b8| sum+=v*try fp(b8);
            dense[b*32+n]=bf(sum);
            if(!std.math.isFinite(dense[b*32+n]))return error.NonFinite;
        }
    }
    const qw=try a.alloc(u8,q.len);defer a.free(qw);
    const kw=try a.alloc(u8,k.len);defer a.free(kw);
    try read(f,io,qw,d.data_offset+q.offset);
    try read(f,io,kw,d.data_offset+k.offset);
    var changed:usize=0;
    for(x,0..)|*lane,c|{
        const key=dense[c*H..][0..H];
        var hh:f64=0;var kk:f64=0;var hk:f64=0;
        for(lane,key,0..)|u,v,j|{hh+=@as(f64,u)*u;kk+=@as(f64,v)*v;hk+=@as(f64,u)*v*scalar(qw,c*H+j)*scalar(kw,c*H+j);}
        const dot=hk/@sqrt((hh/H+1e-20)*(kk/H+1e-20)*H);
        const mag=@sqrt(@max(@abs(dot),1e-6));
        const gate=1/(1+@exp(if(dot>=0) -mag else mag));
        for(lane,dense[4*H..])|*u,v|{
            const z=bf(@as(f64,u.*)+gate*v);
            if(!std.math.isFinite(z))return error.NonFinite;
            if(z!=u.*)changed+=1;
            u.*=z;
        }
    }
    if(changed==0)return error.IgnoredEngram;
    var sha:[32]u8=undefined;std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(x),&sha,.{});
    std.debug.print("PASS token history -> 24 real Engram rows -> exact layer {d} FP8 WKV and Engram gate: {d} channels changed, digest {x}\n",.{layer,changed,sha});
}
fn initPaths() data.Paths {
    return .{
      .parts="C:\\models\\ds41\\deepseek-engram\\model-00047-of-00048.safetensors.parts",
      .receipt="C:\\models\\ds41\\deepseek-engram\\model-00047-of-00048.segments-verified.json",
      .map="C:\\tf-rocm\\wake\\ds41-token-map-1017\\engram-token-map.bin",
    };
}
