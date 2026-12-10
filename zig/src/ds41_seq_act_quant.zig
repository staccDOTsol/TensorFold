
const std=@import("std");
fn e4m3(x:f32) f32{
 const a=@min(@abs(x),448);
 if(a==0)return 0;
 const power=std.math.frexp(a);
 const step=std.math.ldexp(@as(f32,1),@max(power.exponent-1,-6)-3);
 const raw=a/step;
 const low=@floor(raw);
 const fraction=raw-low;
 const q=if(fraction>0.5 or (fraction==0.5 and @mod(low,2)!=0)) low+1 else low;
 return std.math.copysign(@min(q*step,448),x);
}
pub fn bf16(x:f32) f32 {
 const b:u32=@bitCast(x);
 return @bitCast((b+%0x7fff+%((b>>16)&1))&0xffff0000);
}
// DeepSeek shared window K/V uses blocks of 32 with E4M3 values and a
// power-of-two scale, then materializes each value at the BF16 boundary.
pub fn apply(values:[]f32) !void{
 if(values.len==0 or values.len%32!=0)return error.InvalidActivationWidth;
 var p:usize=0;
 while(p<values.len):(p+=32){
  const v=values[p..][0..32];
  var max:f32=0.0001;
  for(v)|x|{if(!std.math.isFinite(x))return error.NonFiniteActivation;max=@max(max,@abs(x));}
  const scaled=max/448;
  const power=std.math.frexp(scaled);
  const factor=std.math.ldexp(@as(f32,1),power.exponent-@as(i32,if(power.significand==0.5) 1 else 0));
  for(v)|*x|{
   const clamped=std.math.clamp(x.*/factor,-448,448);
   x.*=bf16(e4m3(clamped)*factor);
  }
 }
}
test "E4M3 activations clamp, isolate each block, and round ties to even"{
 var v:[64]f32=@splat(0);
 v[0]=448;v[1]=1.0625;v[2]=1.1875;v[3]=-1.0625;v[4]=0.0005;
 v[32]=0.21875;v[33]=0.125;
 try apply(&v);
 try std.testing.expectEqual(@as(f32,448),v[0]);
 try std.testing.expectEqual(@as(f32,1),v[1]);
 try std.testing.expectEqual(@as(f32,1.25),v[2]);
 try std.testing.expectEqual(@as(f32,-1),v[3]);
 try std.testing.expectEqual(@as(f32,0),v[4]);
 try std.testing.expectEqual(@as(f32,0.21875),v[32]);
 try std.testing.expectEqual(@as(f32,0.125),v[33]);
 try std.testing.expectError(error.InvalidActivationWidth,apply(v[0..31]));
}
