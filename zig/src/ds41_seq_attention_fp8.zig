
const std = @import("std"); const aq=@import("ds41_seq_act_quant.zig");
const C = @import("families/deepseek_v41/config.zig").Config;
const oracle = @import("families/deepseek_v41/hip_swa_oracle.zig");
pub const Row = oracle.Row;
pub const max_positions = 64;
pub const State = struct {
    ring: [40][oracle.ring_rows]Row = undefined,
    written: [40]usize = @splat(0),
    compressed: [4][max_positions]Row = undefined,
    groups: [4]usize = @splat(0),
    pending: [4][2]Row = undefined,

    pub fn appendWindow(s:*State,l:usize,pos:usize,k:Row) ![]const Row {
        if (l >= s.written.len or pos >= max_positions or s.written[l] != pos) return error.NonconsecutiveWindow;
        s.ring[l][pos % oracle.ring_rows] = k;
        s.written[l] += 1;
        return &s.ring[l];
    }
};
pub fn sourceSlot(l:usize) !usize {
    return switch(l) {2=>0,8=>1,14=>2,20=>3,else=>error.InvalidCompressorSource};
}
pub fn rotation(c:*const C,pos:usize,compressed:bool) oracle.Rotary {
    const d:f64=@floatFromInt(c.rope_dim);
    const base=if(compressed) c.rope.compress_theta else c.rope.theta;
    const corrected=struct{fn at(dim:f64,o:f64,b:f64,rot:f64) f64 {
        return dim*@log(o/(rot*2*std.math.pi))/(2*@log(b));
    }}.at;
    const orig:f64=@floatFromInt(c.rope.original_max_positions);
    const use_yarn=compressed and c.rope.yarn and orig>0;
    const low=if(use_yarn) @max(@floor(corrected(d,orig,base,c.rope.beta_fast)),0) else 0;
    const high=if(use_yarn) @min(@ceil(corrected(d,orig,base,c.rope.beta_slow)),d-1) else 1;
    var table:oracle.Rotary=undefined;
    for(0..32)|i|{
        const k:f32=@floatFromInt(i);
        var f=1/std.math.pow(f32,@floatCast(base),2*k/@as(f32,@floatCast(d)));
        if(use_yarn){
            const ramp=std.math.clamp((k-@as(f32,@floatCast(low)))/@as(f32,@floatCast(@max(high-low,1e-3))),0,1);
            f=f/@as(f32,@floatCast(c.rope.factor))*ramp+f*(1-ramp);
        }
        const p=@as(f32,@floatFromInt(pos))*f;
        table[i]=@cos(p);table[32+i]=@sin(p);
    }
    return table;
}
fn dot(q:*const Row,k:*const Row) f64 {
    var sum:f64=0;
    for(q,k)|x,y| sum+=@as(f64,x)*y;
    return sum/@sqrt(512.0);
}
pub fn check(dev:*const @import("ds41_real_comp_swa.zig").Swa,state:*State,c:*const C,l:usize,pos:usize,queries:[]f32,kv:*const Row,sinks:*const [256]u8,comp:[]const Row,context:[]f32) !void{
    const rot=rotation(c,pos,c.compressRatio(@intCast(l)) != 0);
    for(0..64)|i|{
        const row=queries[i*512..][0..512];
        oracle.rotateTail(row,rot,false);
        for(row[448..])|*z|z.*=aq.bf16(z.*);
    }
    var key=kv.*;
    oracle.rotateTail(&key,rot,false);
    for(key[448..])|*v|v.*=aq.bf16(v.*); try aq.apply(&key); const cache=try state.appendWindow(l,pos,key);
    try dev.runRows(queries,cache,pos,sinks,&rot,context,comp);
    var peak:f64=0;
    for(0..64)|h|{
        const q:*const Row=queries[h*512..][0..512];
        const s:f32=@bitCast(std.mem.readInt(u32,sinks[h*4..][0..4],.little));
        var hi:f64=s;
        var scores:[oracle.window+max_positions]f64=undefined;
        const first=oracle.firstVisible(pos);
        const n=pos-first+1;
        for(0..n+comp.len)|i|{
            const k=if(i<n) &cache[(first+i)%oracle.ring_rows] else &comp[i-n];
            scores[i]=dot(q,k);
            hi=@max(hi,scores[i]);
        }
        var total=@exp(@as(f64,s)-hi);
        var acc:[512]f64=@splat(0);
        for(scores[0..n+comp.len],0..)|v,i|{
            const k=if(i<n) &cache[(first+i)%oracle.ring_rows] else &comp[i-n];
            const w=@exp(v-hi);
            total+=w;
            for(&acc,k)|*x,y| x.*+=w*y;
        }
        var ref:Row=undefined;
        for(&ref,acc)|*x,v| x.*=@floatCast(v/total);
        oracle.rotateTail(&ref,rot,true);
        for(ref,context[h*512..][0..512])|x,y|{
            const e=@abs(@as(f64,x)-y);
            if(!std.math.isFinite(y) or e>0.000005+0.000005*@abs(@as(f64,x))) return error.PersistentAttentionMismatch;
            peak=@max(peak,e);
        }
    }
    std.debug.print("PASS real AMD decode attention: position {d}, layer {d}, window {d}, compressed {d}, max GPU/CPU abs error {e}\n",.{pos,l,pos-oracle.firstVisible(pos)+1,comp.len,peak});
}
