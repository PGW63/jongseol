import sys;sys.path.insert(0,'src')
import av,cv2,numpy as np,pandas as pd,mujoco,pickle,os
from pathlib import Path
from teleop.real_camera import RealCamera
from teleop.mapping import normalized_to_rad
from autogen.kinematics import Arm
from autogen.episode import CAMERAS
S=sys.argv[1];D=Path('/media/gw/새 볼륨/jongseol/datasets/real_gomsy')
m=mujoco.MjModel.from_xml_path('models/scene/scene_trolley.xml');d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
pm=[i for i in range(m.nmat) if 'pg_frame' in m.mat(i).name]
for g in range(m.ngeom):
    b=m.body(m.geom_bodyid[g]).name
    if m.geom_group[g]>2: continue
    if not b.startswith('so101_'): m.geom_group[g]=4;continue
    pur=m.geom_matid[g] in pm; m.geom_matid[g]=-1; m.geom_rgba[g]=[1,0,1,1] if pur else [0,.0,0,1]
m.vis.headlight.ambient[:]=1;m.vis.headlight.diffuse[:]=0;m.light_active[:]=0
arm=Arm(m);cams={k:RealCamera(m,*CAMERAS[k]) for k in('top','left')}
cid={k:m.camera(CAMERAS[k][0]).id for k in cams};cp0={k:m.cam_pos[c].copy() for k,c in cid.items()};cq0={k:m.cam_quat[c].copy() for k,c in cid.items()}
def feat(mk):
    n=int(mk.sum())
    if n<3500: return None
    ys,xs=np.nonzero(mk);c=np.array([xs.mean(),ys.mean()])
    C=np.cov(np.stack([xs,ys]));w,V=np.linalg.eigh(C);el=np.sqrt(w[1]/w[0])
    return c,n,np.arctan2(V[1,1],V[0,1]),el
def realmask(im,cam):
    h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);k=((h[...,0]>118)&(h[...,0]<162)&(h[...,1]>90)&(h[...,2]>40)).astype(np.uint8)
    if cam=='top': k[:170,:170]=0
    n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((5,5))))
    out=np.zeros_like(k)
    for i in range(1,n):
        if st[i,4]>600: out[l==i]=1
    return out
def simfeat(k,q,cx):
    c=cid[k];m.cam_pos[c]=cp0[k]+cx[3:];dq=np.zeros(4);ang=np.linalg.norm(cx[:3])
    mujoco.mju_axisAngle2Quat(dq,cx[:3]/ang if ang>1e-9 else np.array([1.,0,0]),ang);mujoco.mju_mulQuat(m.cam_quat[c],cq0[k],dq)
    arm.set_q(d,q);mujoco.mj_forward(m,d);im=cams[k].render(d);mk=((im[...,0]>100)&(im[...,2]>100)&(im[...,1]<90)).astype(np.uint8)
    if k=='top': mk[:170,:170]=0
    return feat(mk)
pk=S+'/obs.pkl'
if os.path.exists(pk): obs=pickle.load(open(pk,'rb'))
else:
    obs=[];rng=np.random.default_rng(0)
    for r in sorted(D.glob('pick_*')):
        df=pd.concat([pd.read_parquet(x) for x in sorted((r/'data').rglob('*.parquet'))],ignore_index=True)
        st=np.stack(df['observation.state']).astype(float);ep=df.episode_index.to_numpy();n0=150*25
        v=np.abs(np.diff(st[:n0+1],axis=0)).max(1);ok=np.array([i for i in range(5,n0-5) if v[i-5:i+5].max()<.6])
        ix=sorted(rng.choice(ok,70,replace=False))
        for k in cams:
            with av.open(str(r/f'videos/observation.images.{k}/chunk-000/file-000.mp4')) as vv:
                for i,f in enumerate(vv.decode(video=0)):
                    if i in ix:
                        ft=feat(realmask(f.to_ndarray(format='rgb24'),k))
                        if ft: q=np.radians(st[i]);q[5]=normalized_to_rad('gripper',st[i][5],-.1);obs.append((k,q,ft,r.name,int(ep[i]),i))
                    if i>=ix[-1]: break
    pickle.dump(obs,open(pk,'wb'))
tr=[o for o in obs if o[4]%2==0];te=[o for o in obs if o[4]%2==1]
print('obs',{(k,n):sum(o[0]==k for o in L) for n,L in(('train',tr),('test',te)) for k in cams},flush=True)
def one(o,off,cx):
    q=o[1].copy();q[:5]+=np.radians(off);f=simfeat(o[0],q,cx)
    if f is None: return np.array([8.,8.,0.])
    da=(f[2]-o[2][2]+np.pi/2)%np.pi-np.pi/2;w=1. if min(f[3],o[2][3])>1.6 else 0.
    return np.array([*(f[0]-o[2][0])/10,np.degrees(da)/10*w])
PR=np.array([15,4,4,5,15]);CP={'top':np.array([.07]*3+[.04]*3),'left':np.array([.03]*3+[.015]*3)}
def unpack(x): return x[:5],{'top':x[5:11],'left':x[11:17]}
def fit(L,use,freecam=True,prior=True,n=8):
    L=[o for o in L if o[0] in use];x=np.load(S+'/x_top2.npy').copy();h=np.array([1.]*5+([.01]*3+[.006]*3)*2)
    for it in range(n):
        off,cx=unpack(x);A=np.zeros((17,17));b=np.zeros(17);cost=0
        for o in L:
            r=one(o,off,cx[o[0]]);J=np.zeros((3,17));base=5 if o[0]=='top' else 11
            for j in list(range(5))+(list(range(base,base+6)) if freecam else []):
                x2=x.copy();x2[j]+=h[j];o2,c2=unpack(x2);J[:,j]=(one(o,o2,c2[o[0]])-r)/h[j]
            J=np.clip(J,-1e3,1e3);w=1/(1+np.linalg.norm(r)**2)**.5;A+=w*J.T@J;b+=w*J.T@r;cost+=w*r@r
        if prior:
            P=np.concatenate([1/PR**2,1/CP['top']**2,1/CP['left']**2])*KP;A+=np.diag(P);b+=P*x
        st=np.linalg.solve(A+1e-6*np.eye(17)*A.max(),b);st[:5]=np.clip(st[:5],-6,6);st[5:]=np.clip(st[5:],-.05,.05);x=x-st
        if np.abs(st[:5]).max()<.1: break
    return x,np.sqrt(np.diag(np.linalg.pinv(A)))
def ev(L,x):
    off,cx=unpack(x);o={}
    for k in cams:
        E=[np.linalg.norm(one(q,off,cx[k])[:2]*10) for q in L if q[0]==k];o[k]=(len(E),round(float(np.median(E)),1),round(float(np.percentile(E,80)),1))
    return o
rs=np.random.default_rng(1);sub=lambda L,n:[L[i] for i in rs.permutation(len(L))[:n]]
print('보정 전 test',ev(te,np.zeros(17)),flush=True)


A=sub(tr,150)
KP=float(sys.argv[2])
x,sd=fit(A,['top','left'],True,True,5);print('prior',KP,x[:5].round(1),'top %.1f도 %.0fmm'%(np.degrees(np.linalg.norm(x[5:8])),1e3*np.linalg.norm(x[8:11])),'left %.1f도 %.0fmm'%(np.degrees(np.linalg.norm(x[11:14])),1e3*np.linalg.norm(x[14:17])),'test',ev(te,x),flush=True)
np.save(S+'/xp_%g.npy'%KP,x)
