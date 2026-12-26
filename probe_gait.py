"""Exploratory oscillator. Phase here is external. Final candidates must be self-contained in ONNX."""
from stance import *

def harmonic_table(p,T):
    f=p.get("f",2.)
    phase=2*np.pi*f*np.arange(round(T*HZ)).reshape(-1,1)/HZ
    h=p.get("h",.035);k=p.get("k",.46)
    A=p.get("a",-.03);B=p.get("b",.17);r=p.get("r",.5)
    L=p.get("front",.06)
    s=np.sin(phase);c=np.cos(phase)
    signs=LR if p.get("yaw",False) else DIAG
    q=np.empty((len(phase),4,4))
    q[:,:,0]=h*LR+p.get("lean",0.) + (A*np.sin(phase+p.get("ph",0.)))*signs + L*FB*c + p.get("frontsin",0.)*FB*s
    q[:,:,1]=(-k*.5+p.get("bias",0.))*FB +r*B*LR*c +p.get("pitch",0.)-.5*p.get("skew",0.)*DIAG+p.get("ps",0.)*LR*s
    q[:,:,2]=k*FB-B*LR*c+p.get("skew",0.)*DIAG
    q[:,:,3]=-p.get("vx",0.)/.081+LR*(p.get("turn",0.)*.18/.081+p.get("w",0.)*s+p.get("wc",0.)*c)
    return ((q.reshape(len(phase),16)-DEFAULT)/SCALE)[:,PER].astype(np.float32)
def lawmake(net,p,T):
    table=harmonic_table(p,T)
    frames=round(p.get("ramp",.32)*HZ)
    gy=p.get("gy",0.);gx=p.get("gx",0.);gw=p.get("gw",0.);groll=p.get("groll",0.)
    class Osc:
        tick=0
        def __call__(self,s):
            if not np.any(s[6:9]):return net(s)
            j=self.tick
            if j==0:self.initial=s[-16:].copy()
            w=min(1.,(j+1)/frames) if frames>0 else 1.
            a=table[j].copy()
            wz=s[2]*4.-s[8]
            a[:12:3]+=(-gy*wz*FB-gx*s[0]*4+groll*s[4])/.125
            a[12:]+=(-gw*wz*.18/.081/5)*LR
            self.tick+=1
            return (self.initial*(1-w)+a*w) if w<1. else a
    return Osc()

def test(r,p,T=4,stop=0,axis=1,record=False):
    v=r.run(lawmake(r.base,p,T),constant(np.eye(3)[axis]*.05,T,stop),detail=record)
    m=summarize(v,T,axis,.05)
    N=int(T*50)
    tran=rel(v["s"])
    m["x2"],m["y2"],m["w2"]=(tran[N]-tran[N//2])/(T*.5)
    m["wiggle"]=float(np.ptp(tran[N//2:N,2]))
    return m,v
def show(m,keys="x2 y2 w2 omega_rms wiggle peak_tilt tau2 peak_joint"):
    return " ".join(f"{m[k]:.4f}" if abs(m[k])<10 else str(round(m[k],1)) for k in keys.split())
if __name__=="__main__":
    rig=Rig()
    for front,b in [(.06,.17),(.04,.205),(.07,.135)]:
        for gy,gw,w in ((0,0,0),(.02,0,0),(.05,0,0),(0,3,0),(0,10,0),(0,9,-.8),(0,8,1.2),(.02,6,-1.)):
            p=dict(a=-.039,b=b,front=front,gy=gy,gw=gw,w=w)
            m,q=test(rig,p)
            print(front,b,gy,gw,w,show(m),flush=True)
