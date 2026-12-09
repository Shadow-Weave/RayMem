"""Bounded pose-only atlas. No RGB/features/flow/matching or observation archive.
The only growing state is the explicitly permitted camera history.
Diagnostic events are external outputs, never used for read/write decisions.
"""
import numpy as np
from collections import deque
N=880;W=128;H=64
y,x=np.mgrid[:22,:40];UV=np.stack([(x+.5)/40,(y+.5)/22,np.ones_like(x)],-1).reshape(N,3)
def center(v):return -v[:3,:3].T@v[:3,3]
def blocks(z):return z.reshape(16,22,2,40,2).transpose(1,3,0,2,4).reshape(N,64)
def unblocks(z):return z.reshape(22,40,16,2,2).transpose(2,0,3,1,4).reshape(16,44,80)
class Bank:
 def __init__(self,cap=4,latent_mode=True,scale=1.,policy='first'):
  assert cap==4 and policy in ['first','latest'];self.cap=cap;self.scale=max(float(scale),1e-6);self.policy=policy
  self.content=np.zeros((cap,H,W,64),np.float16);self.valid=np.zeros((cap,H,W),bool)
  self.stamps=np.full((cap,H,W),-1,np.int32);self.uv=np.zeros((cap,H,W),np.uint16)
  self.charts={};self.history={};self.last_stamp=0;self.next_chart=0;self.events=deque(maxlen=1)
 def fixed_bytes(self):return sum(x.nbytes for x in [self.content,self.valid,self.stamps,self.uv])+sum(c['view'].nbytes+c['k'].nbytes for c in self.charts.values())
 def bytes(self):return self.fixed_bytes()+sum(v.nbytes+k.nbytes for v,k in self.history.values())
 def payload_bytes(self):return int(self.valid.sum())*128
 def project(self,v,k,c):
  ray=UV@np.linalg.inv(k).T@v[:3,:3]@c['view'][:3,:3].T;p=ray@c['k'].T
  xy=p[:,:2]/np.maximum(p[:,2:],1e-9);pos=(xy-.5)*[40,22]+[W/2,H/2]
  ij=np.floor(np.clip(pos,-100000,100000)).astype(int)
  ok=(p[:,2]>1e-7)&np.isfinite(pos).all(1)&(ij[:,0]>=0)&(ij[:,0]<W)&(ij[:,1]>=0)&(ij[:,1]<H)
  return ij,ok,pos
 def write(self,frame,view,k,stamp,z=None):
  assert stamp==self.last_stamp+4 and z.shape==(16,44,80) and np.isfinite(z).all()
  # frame is deliberately unused: callers keep the same VAE/write interface.
  view=np.asarray(view,np.float32);k=np.asarray(k,np.float32);self.history[stamp]=(view.copy(),k.copy())
  candidates=[]
  for slot,c in self.charts.items():
   ij,ok,pos=self.project(view,k,c);dist=np.linalg.norm(center(view)-center(c['view']))
   if ok.mean()>=.8 and dist<=2*self.scale:candidates.append((float(ok.mean())/(1+(dist/self.scale)**2),-c['id'],slot,ij,ok,pos))
  created=not candidates;evicted=None
  if created:
   if len(self.charts)<self.cap:slot=next(j for j in range(self.cap) if j not in self.charts)
   else:
    slot=min(self.charts,key=lambda j:(self.charts[j]['last_read'],self.charts[j]['birth']))
    evicted={'chart':self.charts[slot]['id'],'lost_content_tokens':int(self.valid[slot].sum())}
   self.content[slot].fill(0);self.valid[slot].fill(False);self.stamps[slot].fill(-1);self.uv[slot].fill(0)
   self.charts[slot]={'id':self.next_chart,'view':view.copy(),'k':k.copy(),'birth':stamp,'last_read':-1,'writes':0};self.next_chart+=1
   ij,ok,pos=self.project(view,k,self.charts[slot])
  else:_,_,slot,ij,ok,pos=max(candidates,key=lambda a:a[:2])
  c=self.charts[slot];status=np.zeros(N,np.uint8);raw=blocks(z)
  # Multiple source patches landing in one cell: center-distance then source UV.
  order=sorted(np.flatnonzero(ok),key=lambda q:(float(((pos[q]-(ij[q]+.5))**2).sum()),int(q)))
  used=set();writes=0;collisions=0
  for q in order:
   xx,yy=ij[q];cell=(int(yy),int(xx))
   if cell in used:status[q]=5;continue
   used.add(cell);occupied=bool(self.valid[slot,yy,xx])
   if occupied:
    collisions+=1
    if self.policy=='first':status[q]=2;continue
   self.content[slot,yy,xx]=raw[q];self.valid[slot,yy,xx]=True;self.stamps[slot,yy,xx]=stamp;self.uv[slot,yy,xx]=q
   status[q]=3 if occupied else 1;writes+=1
  c['writes']+=1;self.last_stamp=stamp
  event={'stamp':stamp,'chart':c['id'],'created':created,'evicted':evicted,'reason':'pose_coverage_or_distance' if created else 'pose_continuation','committed_after_block':(stamp+15)//16,'new':int((status==1).sum()),'shared':0,'replacement':int((status==3).sum()),'uncertain_overlap':0,'unsupported_layout':int((status==0).sum()),'kept_old_collision':int((status==2).sum()),'quantization_collision':int((status==5).sum()),'address_collisions':collisions,'status':status.reshape(22,40).tolist(),'persistent_bytes':self.bytes(),'fixed_array_bytes':self.fixed_bytes(),'payload_bytes':self.payload_bytes(),'live_charts':len(self.charts),'total_created':self.next_chart}
  self.events.append(event);return event
 def read(self,views,ks,cutoff):
  assert self.last_stamp<=cutoff
  latent=np.zeros((1,4,16,44,80),np.float16);valid=np.zeros((4,22,40),bool);st=np.full((4,22,40),-1,np.int32);uv=np.full((4,22,40),-1,np.int16)
  vm=np.broadcast_to(np.eye(4,dtype=np.float32),(4,22,40,4,4)).copy();intr=np.broadcast_to(np.eye(3,dtype=np.float32),(4,22,40,3,3)).copy();meta=[]
  for t,(v,k) in enumerate(zip(views,ks)):
   options=[]
   for slot,c in self.charts.items():
    ij,ok,_=self.project(v,k,c);good=ok.copy();ii=np.flatnonzero(ok);good[ii]=self.valid[slot,ij[ii,1],ij[ii,0]]
    dist=float(np.linalg.norm(center(v)-center(c['view'])));score=good.mean()/(1+(dist/self.scale)**2)
    options.append((score,-c['id'],slot,ij,good,dist))
   if not options or max(a[0] for a in options)<=0:meta.append({'slot':t,'valid_tokens':0,'chart':None,'reference':None,'sources':[],'source_count':0});continue
   _,_,slot,ij,good,dist=max(options,key=lambda a:a[:2]);c=self.charts[slot];c['last_read']=cutoff
   q=np.flatnonzero(good);xx,yy=ij[q].T;flat=np.zeros((N,64),np.float16);flat[q]=self.content[slot,yy,xx];latent[0,t]=unblocks(flat)
   valid[t]=good.reshape(22,40);st[t].flat[q]=self.stamps[slot,yy,xx];uv[t].flat[q]=self.uv[slot,yy,xx]
   for source in np.unique(st[t][valid[t]]):
    assert 0<source<=cutoff
    mask=st[t]==source;vm[t][mask],intr[t][mask]=self.history[int(source)]
   ss,nn=np.unique(st[t][valid[t]],return_counts=True)
   meta.append({'slot':t,'valid_tokens':int(good.sum()),'chart':c['id'],'reference':c['birth'],'ref_distance':dist,'coverage':float(good.mean()),'sources':[{'stamp':int(a),'time':float(a/16),'tokens':int(b)} for a,b in zip(ss,nn)],'source_count':len(ss)})
  return {'latent':latent,'valid':valid,'donor_stamps':st,'donor_patch_ids':uv,'source_viewmats':vm,'source_Ks':intr,'meta':meta}
 def snapshot(self):
  charts=[]
  for slot,c in self.charts.items():
   ss,nn=np.unique(self.stamps[slot][self.valid[slot]],return_counts=True);tokens=int(self.valid[slot].sum())
   charts.append({'id':c['id'],'birth':c['birth'],'writes':c['writes'],'tokens':tokens,'birth_fraction':float((self.stamps[slot][self.valid[slot]]==c['birth']).sum()/max(tokens,1)),'sources':[{'stamp':int(a),'tokens':int(b)} for a,b in zip(ss,nn)]})
  return {'charts':charts,'persistent_bytes':self.bytes(),'fixed_array_bytes':self.fixed_bytes(),'payload_bytes':self.payload_bytes(),'total_created':self.next_chart,'last_stamp':self.last_stamp,'action_history_bytes':sum(v.nbytes+k.nbytes for v,k in self.history.values())}
