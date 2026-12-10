
const std=@import("std");
pub const block_size=8;
pub const block_budget=2048;
pub const key_budget=512;
const Ranked=struct{ id:u32, score:f32 };

fn normalized(v:f32) f32 {
    return if(std.math.isNan(v)) -std.math.inf(f32) else if(v==0) 0 else v;
}
fn first(_:void,a:Ranked,b:Ranked) bool {
    return a.score>b.score or (a.score==b.score and a.id<b.id);
}
fn ascending(_:void,a:i32,b:i32) bool{return a<b;}

/// CPU oracle for source-layer candidate blocks. The newest visible block
/// always participates; invisible, NaN-only, and -infinity-only older blocks do not.
pub fn candidateMask(a:std.mem.Allocator,scores:[]const f32,visible:usize,out:[]bool) !void {
    if(visible>scores.len or visible>std.math.maxInt(i32) or out.len!=(visible+7)/8)return error.InconsistentVisibility;
    @memset(out,false);
    if(visible==0)return;
    const ranks=try a.alloc(Ranked,out.len);defer a.free(ranks);
    for(ranks,0..)|*r,i|{
        var m:f32=-std.math.inf(f32);
        for(scores[i*block_size..@min((i+1)*block_size,visible)])|v|m=@max(m,normalized(v));
        r.*=.{.score=if(i+1==out.len) std.math.inf(f32) else m,.id=@intCast(i)};
    }
    // An already +inf old block cannot displace the newest pin.
    out[out.len-1]=true;
    std.mem.sort(Ranked,ranks[0..out.len-1],{},first);
    for(ranks[0..@min(out.len-1,block_budget-1)])|r|{
        if(r.score == -std.math.inf(f32))break;
        out[r.id]=true;
    }
}

/// Stable descending score selection, with lowest-ID ties and ascending
/// returned IDs. A selected candidate block counts only its visible keys.
pub fn select(a:std.mem.Allocator,scores:[]const f32,visible:usize,mask:?[]const bool,out:*[key_budget]i32) !usize{
    if(visible>scores.len or visible>std.math.maxInt(i32))return error.InconsistentVisibility;
    if(mask)|m|if(m.len!=(visible+7)/8)return error.InconsistentVisibility;
    @memset(out,-1);
    const ranks=try a.alloc(Ranked,visible);defer a.free(ranks);
    var count:usize=0;
    for(scores[0..visible],0..)|v,i|{
        if(mask)|m|if(!m[i/block_size])continue;
        ranks[count]=.{.id=@intCast(i),.score=normalized(v)};
        count+=1;
    }
    std.mem.sort(Ranked,ranks[0..count],{},first);
    const n=@min(count,key_budget);
    for(ranks[0..n],out[0..n])|r,*j|j.*=@intCast(r.id);
    std.mem.sort(i32,out[0..n],{},ascending);
    return n;
}

test "64k visible keys respect the 2048-block mask, newest pin and stable top 512"{
    const a=std.testing.allocator;
    const span=64_000;
    const scores=try a.alloc(f32,span+1);defer a.free(scores);
    @memset(scores,0);
    scores[span-1]= -10_000;
    scores[span]=std.math.inf(f32);
    const mask=try a.alloc(bool,span/block_size);defer a.free(mask);
    try candidateMask(a,scores,span,mask);
    var kept:usize=0;
    for(mask)|v|kept+=@intFromBool(v);
    try std.testing.expectEqual(@as(usize,2048),kept);
    try std.testing.expect(mask[0] and mask[2046] and !mask[2047] and mask[mask.len-1]);
    var out:[512]i32=undefined;
    try std.testing.expectEqual(@as(usize,512),try select(a,scores,span,mask,&out));
    for(out,0..)|id,i|try std.testing.expectEqual(@as(i32,@intCast(i)),id);
    scores[span-2]=10;
    try std.testing.expectEqual(@as(usize,512),try select(a,scores,span,mask,&out));
    try std.testing.expectEqual(@as(i32,span-2),out[511]);
}
test "short-prefix and partial blocks do not admit future or masked keys"{
    const a=std.testing.allocator;
    const samples=[_]f32{0,-0.0,std.math.nan(f32),4,0,0,0,0,8,9,10};
    var out:[512]i32=undefined;
    try std.testing.expectEqual(@as(usize,1),try select(a,&samples,9,&.{false,true},&out));
    try std.testing.expectEqual(@as(i32,8),out[0]);
    try std.testing.expectEqual(@as(i32,-1),out[1]);
    try std.testing.expectEqual(@as(usize,9),try select(a,&samples,9,null,&out));
    try std.testing.expectError(error.InconsistentVisibility,select(a,&samples,12,null,&out));
}
