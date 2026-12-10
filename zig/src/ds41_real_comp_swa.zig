const std=@import("std");const hip=@import("hip/runtime.zig");const Module=@import("hip/module.zig").Module;const Stream=@import("hip/stream.zig").Stream;const B=@import("hip/memory.zig").DeviceBuffer;const gpu=@import("hip/launch.zig");
pub const Swa=struct{
 module:Module,r:*const hip.Runtime,s:Stream,
 pub fn run(self:*const Swa,q:[]const f32,k:*const [512]f32,sink:[]const u8,rot:*const [64]f32,out:[]f32,comp:?*const [512]f32)!void{
  if(q.len!=32768 or out.len!=32768 or sink.len!=256)return error.BadShape;
  var dq=try B.fromHost(self.r,std.mem.sliceAsBytes(q));defer dq.free();
  var dk=try B.alloc(self.r,256*512*4);defer dk.free();try dk.upload(0,std.mem.asBytes(k));
  var ds=try B.fromHost(self.r,sink);defer ds.free();
  var dr=try B.fromHost(self.r,std.mem.asBytes(rot));defer dr.free();
  var dc=try B.alloc(self.r,512*4);defer dc.free();if(comp)|row|try dc.upload(0,std.mem.asBytes(row)); var dst=try B.alloc(self.r,out.len*4);defer dst.free();
  var a:gpu.Args=.{};
  try a.add(dq.base());try a.add(dk.base());try a.add(ds.base());try a.add(dr.base());try a.add(@as(c_int,0));try a.add(dst.base());try a.add(dc.base());try a.add(@as(c_int,@intFromBool(comp!=null)));
  try gpu.launch(try self.module.function("tf_dsv41_swa_dense_f32"),.{.grid=.{.x=64},.block=.{.x=256}},self.s,&a);
  try self.s.synchronize();try dst.download(0,std.mem.sliceAsBytes(out));
 }
 pub fn runRows(self:*const Swa,q:[]const f32,k:[]const [512]f32,pos:usize,sink:[]const u8,rot:*const [64]f32,out:[]f32,comp:[]const [512]f32)!void{
  if(q.len!=32768 or out.len!=32768 or sink.len!=256 or k.len!=256 or pos>=2147483647 or comp.len>512)return error.BadShape;
  var dq=try B.fromHost(self.r,std.mem.sliceAsBytes(q));defer dq.free();
  var dk=try B.alloc(self.r,256*512*4);defer dk.free();
  const first=pos -| 127;
  for(first..pos+1)|i|try dk.upload((i%256)*512*4,std.mem.asBytes(&k[i%256]));
  var ds=try B.fromHost(self.r,sink);defer ds.free();
  var dr=try B.fromHost(self.r,std.mem.asBytes(rot));defer dr.free();
  var dc=try B.alloc(self.r,@max(comp.len,1)*512*4);defer dc.free();
  if(comp.len>0)try dc.upload(0,std.mem.sliceAsBytes(comp));
  var dst=try B.alloc(self.r,out.len*4);defer dst.free();
  var a:gpu.Args=.{};try a.add(dq.base());try a.add(dk.base());try a.add(ds.base());try a.add(dr.base());try a.add(@as(c_int,@intCast(pos)));try a.add(dst.base());try a.add(dc.base());try a.add(@as(c_int,@intCast(comp.len)));
  try gpu.launch(try self.module.function("tf_dsv41_swa_dense_f32"),.{.grid=.{.x=64},.block=.{.x=256}},self.s,&a);
  try self.s.synchronize();try dst.download(0,std.mem.sliceAsBytes(out));
 }
};