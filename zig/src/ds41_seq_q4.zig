
const std=@import("std");
const g=@import("core/gguf.zig");
const B=@import("hip/memory.zig").DeviceBuffer;
const gpu=@import("hip/launch.zig");
const M=@import("hip/module.zig").Module;
pub const Q4=struct{
 module:M,r:*const @import("hip/runtime.zig").Runtime,s:@import("hip/stream.zig").Stream,
 pub fn run(self:*const Q4,encoded:[]const u8,x:[]const f32,out:[]f32)!f64{
    if(x.len==0 or x.len%256!=0 or out.len==0 or encoded.len!=(x.len/256)*144*out.len)return error.BadQ4Shape;
    var dw=try B.fromHost(self.r,encoded);defer dw.free();
    var dx=try B.fromHost(self.r,std.mem.sliceAsBytes(x));defer dx.free();
    var dy=try B.alloc(self.r,out.len*4+32);defer dy.free();try dy.fill8(0xa5);
    var args:gpu.Args=.{};try args.add(dw.base());try args.add(dx.base());try args.add(dy.base());try args.add(@as(u32,@intCast(x.len)));try args.add(@as(u32,@intCast(out.len)));
    try gpu.launch(try self.module.function("tf_ds41_q4k_wave"),.{.grid=.{.x=@intCast((out.len+7)/8)},.block=.{.x=256}},self.s,&args);
    try self.s.synchronize();try dy.download(0,std.mem.sliceAsBytes(out));
    var canary:[32]u8=undefined;try dy.download(out.len*4,&canary);
    if(!std.mem.allEqual(u8,&canary,0xa5))return error.Q4ProjectionOverrun;
    var peak:f64=0;
    for(out,0..)|v,j|{
        if(!std.math.isFinite(v))return error.Q4ProjectionNonFinite;
        if(j%257!=0 and j+1!=out.len)continue;
        var ref:f64=0;
        const stride=x.len/256*144;
        for(0..x.len/256)|b|{
            var weights:[256]f32=undefined;
            try g.affine.decodeBlock(.q4_k,encoded[j*stride+b*144..][0..144],&weights);
            for(weights,x[b*256..][0..256])|w,t|ref+=@as(f64,w)*t;
        }
        const e=@abs(@as(f64,v)-ref);
        if(e>0.00003+0.00003*@abs(ref))return error.Q4ProjectionParity;
        peak=@max(peak,e);
    }
    return peak;
 }
};
