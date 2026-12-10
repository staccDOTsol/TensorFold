
const std=@import("std");
const lut=[16]f32{0,0.5,1,1.5,2,3,4,6,-0.0,-0.5,-1,-1.5,-2,-3,-4,-6};
pub const key_width=128;
pub const heads=32;
pub const PackedKey=extern struct{codes:[64]u8,scales:[4]u8};
pub const PackedQuery=[heads]PackedKey;
comptime{if(@sizeOf(PackedKey)!=68)@compileError("DeepSeek index key layout drift");}

fn scale(c:u8) !f32 {
    if(c==255)return error.NonFiniteIndexScale;
    if(c==0)return @bitCast(@as(u32,0x00400000));
    return @bitCast(@as(u32,c)<<23);
}
fn nibble(row:*const PackedKey,i:usize) f32 {
    const b=row.codes[i/2];
    return lut[if(i%2==0) b&15 else b>>4];
}

/// Source-compatible indexer scoring for pre-packed query/key rows. No
/// candidate scores are computed until their rows are visible.
pub fn score(query:*const PackedQuery,key:*const PackedKey,weights:*const [heads]f32) !f32 {
    var sk:[4]f32=undefined;
    for(&sk,key.scales)|*v,b|v.*=try scale(b);
    var total:f32=0;
    for(query,weights)|*q,w|{
        if(!std.math.isFinite(w))return error.NonFiniteIndexWeight;
        var ds:[4]f32=undefined;
        for(&ds,0..)|*weight,group|{
            const begin=group*32;
            var sum:f32=0;
            for(begin..begin+32)|j|sum+=nibble(q,j)*nibble(key,j);
            weight.*=(sum*try scale(q.scales[group]))*sk[group];
        }
        const dot=((ds[0]+ds[1])+ds[2])+ds[3];
        if(!std.math.isFinite(dot))return error.NonFiniteIndexScore;
        total+=@max(dot,0)*(w/64.0);
    }
    if(!std.math.isFinite(total))return error.NonFiniteIndexScore;
    return total;
}

test "index E2M1/E8M0 scales, head weights, ReLU, invalid and finite overflow"{
    var q:PackedQuery=@splat(.{.codes=@splat(0),.scales=@splat(127)});
    var k:PackedKey=.{.codes=@splat(0x22),.scales=@splat(127)};
    var weights:[heads]f32=@splat(0);
    q[0].codes=@splat(0x22);
    q[0].scales[1]=128;
    q[1].codes=@splat(0xaa);
    weights[0]=2;
    weights[1]=32;
    try std.testing.expectEqual(@as(f32,5),try score(&q,&k,&weights));
    k.scales[0]=255;
    try std.testing.expectError(error.NonFiniteIndexScale,score(&q,&k,&weights));
    k.scales[0]=254;
    q[0].scales[0]=254;
    try std.testing.expectError(error.NonFiniteIndexScore,score(&q,&k,&weights));
}

/// FP4 index activations use an exact power-of-two E8M0 scale per 32,
/// with RNE E2M1 nibbles. Key rows and each query head share this layout.
pub fn pack(values:*const [key_width]f32) !PackedKey {
    var out:PackedKey=.{.codes=@splat(0),.scales=undefined};
    for(0..4)|group|{
        const row=values[group*32..][0..32];
        var mag:f32=6*0x1p-126;
        for(row)|v|{
            if(!std.math.isFinite(v))return error.NonFiniteIndexInput;
            mag=@max(mag,@abs(v));
        }
        const f=std.math.frexp(mag/6);
        const exp=f.exponent-@as(i32,if(f.significand==0.5) 1 else 0);
        if(exp>127 or exp < -126)return error.IndexScaleOutOfRange;
        out.scales[group]=@intCast(exp+127);
        const step=try scale(out.scales[group]);
        for(row,0..)|v,j|{
            const y=@abs(v/step);
            var c:u8=0;
            while(c<7):(c+=1){
                const mid=(lut[c]+lut[c+1])*0.5;
                if(y<mid or (y==mid and c%2==0))break;
            }
            if(std.math.signbit(v))c|=8;
            const i=group*32+j;
            out.codes[i/2]|=if(j%2==0) c else c<<4;
        }
    }
    return out;
}
test "E2M1 uses RNE signs, blocks and the E8M0 scale floor"{
    var row:[128]f32=@splat(0);
    row[0]=6;row[1]=0.25;row[2]=0.75;row[3]=-1.25;
    row[32]=12;row[33]=1.5;
    const p=try pack(&row);
    try std.testing.expectEqualSlices(u8,&.{127,128,1,1},&p.scales);
    try std.testing.expectEqualSlices(u8,&.{7,0xa2},p.codes[0..2]);
    try std.testing.expectEqual(@as(u8,0x27),p.codes[16]);
    row[127]=std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteIndexInput,pack(&row));
}