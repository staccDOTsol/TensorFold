const std=@import("std");const g=@import("core/gguf.zig");
const W=5120;const V=129280;const stride=W/256*144;
fn bf(x:f64)f32{const y:f32=@floatCast(x);const bits:u32=@bitCast(y); return @bitCast((bits+%0x7fff+%((bits>>16)&1))&0xffff0000);}
fn rd(f:std.Io.File,io:std.Io,b:[]u8,off:u64)!void{ if(try f.readPositionalAll(io,b,off)!=b.len)return error.TruncatedHead; }
pub fn run(f:std.Io.File,io:std.Io,a:std.mem.Allocator,d:*const g.Document,streams:*const [4][W]f32,pre:[4]f64)!u32{
    const nw=d.getTensor("output_norm.weight") orelse return error.MissingHead;
    const hw=d.getTensor("output.weight") orelse return error.MissingHead;
    if(nw.kind!=.f32 or nw.len!=W*4 or hw.kind!=.q4_k or hw.rank!=2 or hw.shape[0]!=W or hw.shape[1]!=V or hw.len!=V*stride)return error.BadHead;
    var n:[W*4]u8=undefined;try rd(f,io,&n,d.data_offset+nw.offset);
    var row:[W]f32=undefined;var norm:f64=0;
    for(&row,0..)|*v,j|{var x:f64=0;for(0..4)|k|x+=pre[k]*streams[k][j];v.*=bf(x);norm+=@as(f64,v.*)*v.*;}
    const inv=1/@sqrt(norm/W+1e-20);
    for(&row,0..)|*v,j|{const w:f32=@bitCast(std.mem.readInt(u32,n[j*4..][0..4],.little));v.*=bf(@as(f64,v.*)*w*inv);}
    const page=64;const buf=try a.alloc(u8,page*stride);defer a.free(buf);
    var hashes=std.crypto.hash.sha2.Sha256.init(.{});
    var best:f32=-std.math.inf(f32);var index:usize=0;
    const F=@Vector(16,f32);
    for(0..V/page)|i|{
        try rd(f,io,buf,d.data_offset+hw.offset+i*buf.len);
        for(0..page)|j|{
            var acc:F=@splat(0);
            for(0..W/256)|k|{
                var w:[256]f32=undefined;
                try g.affine.decodeBlock(.q4_k,buf[j*stride+k*144..][0..144],&w);
                for(0..16)|b|{const av:F=w[b*16..][0..16].*; const bv:F=row[k*256+b*16..][0..16].*;acc=@mulAdd(F,av,bv,acc);}
            }
            const logit=@reduce(.Add,acc);
            if(!std.math.isFinite(logit))return error.NonFiniteLogit;
            hashes.update(std.mem.asBytes(&logit));
            if(logit>best){best=logit;index=i*page+j;}
        }
    }
    const digest=hashes.finalResult();std.debug.print("PASS all 40 decode blocks -> normalized output head -> {d} logits: greedy token {d}, score {d:.5}, digest {x}\n",.{V,index,best,digest}); return @intCast(index);
}