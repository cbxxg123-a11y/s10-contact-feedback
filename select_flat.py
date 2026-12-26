"""Local flat-ground development, uses no held-back conditions. Search is not part of the policy."""
from orbit import *
import time,sys,csv,os
def priority():
    if os.name=="nt":
        import ctypes
        try:
            proc=ctypes.windll.kernel32.GetCurrentProcess
            proc.restype=ctypes.c_void_p
            ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(proc()),0x4000)
        except OSError:pass
def bounds(axis):
    box=dict(h=(.025,.012,-.035,.065),k=(.26,.034,.135,.41),L=(.058,.009,.02,.11),ls=(0.,.011,-.05,.05),
        gy=(.03,.012,-.005,.08),gw=(5.,2.,.1,12.),w=(-1.,.38,-3.,2.),wc=(-.67,.45,-2.,1.5),
        ell=(.008,.008,-.02,.04),gx=(0.,.008,-.025,.025),expo=(.7,.2,.2,1.8),
        f=(2.,.17,1.25,2.85),vx0=(0.,.002,-.012,.012),yaw0=(0.,.025,-.12,.12))
    if axis==1: box.update(yc=(.022,.006,-.045,.06),ys=(.014,.008,-.055,.065))
    else: box.update(zc=(.021,.006,-.04,.055),zs=(.014,.007,-.045,.04),yc=(0.,.004,-.025,.025),ys=(0.,.004,-.025,.025))
    return box
def start(axis,sign):
    center=config(axis,sign<0)
    center.update(expo=.7)
    if axis==1:
        if sign>0:center.update(k=.28,L=.065,yc=.023,ys=.015,h=.029)
        else:center.update(h=.027,k=.307,L=.064,yc=-.014,ys=-.032)
    if axis==2:
        center.update(L=.055,k=.25,expo=.45,ell=.008)
        if sign<0:center.update(zc=-.020,zs=-.013)
    return center
def scaled(p,t):
    x=abs(t/.05)
    a={**p}
    for key in ["yc","ys","zc","zs"]:a[key]*=x**p["expo"]
    for key in ["vx0","yaw0"]:a[key]*=min(1.,x/.75)
    return a
def result(r,p,axis,target,T=3,stop=0):
    m,z=assess(r,create(r.base,scaled(p,target)),axis,target,T,stop)
    sp=np.array([m["xf"],m["yf"],m["wf"]])
    trans=np.array([m["x"],m["y"],m["yaw"]])/T
    toler=np.array([.006,.006,.008])
    toler[axis]=abs(target)*.15
    d=np.eye(3)[axis]*target
    def norm(v):return np.sqrt(1+(v/toler)**2).sum()-3
    L=1.5*norm(sp-d)+.5*norm(trans-d)+.33*norm((np.array([m["x2"],m["y2"],m["w2"]])-d))
    rating=L+1.27*(m["omega_rms"]/.20)**1.5 + .32*(m["rough"]/.06)+.22*(m["tau2"]/130.)+.7*(m["peak_joint"]/35.)**2 +.6*(m["peak_tilt"]/.035)**1.6 + 1.7*(max(0.,m["peak_joint"]-37)/7.)**2+10.*m["fall"]
    return float(rating),m
def evaluate(r,p,axis,sign,T):
    cases=[]
    for factor in [1.,CMD[axis]]:
        try:
            l,m=result(r,p,axis,.05*sign*factor,T)
        except ValueError:return 1e4,[]
        cases.append((l,m))
        if l>18:break
    if len(cases)==1:return cases[0][0]+5,cases
    return .57*cases[0][0]+.43*cases[1][0]+.08*max(cases[0][0],cases[1][0]),cases
def explore(r,axis,sign,seed=4305,n=28,K=21,T=3):
    label="y" if axis==1 else "w"
    label=label+("pos" if sign>0 else "neg")
    box=bounds(axis);keys=list(box)
    vals,sd,lo,hi=np.array(list(box.values())).T
    center=start(axis,sign)
    x0=np.array([center[k] for k in keys])
    rng=np.random.default_rng(seed)
    path=P/"reports"/f"scan_{label}_{seed}.jsonl"
    best=1e10
    history=[]
    t=time.time()
    with path.open("x",encoding="utf-8") as out:
        for i in range(K):
            if i==0:
                sample=x0+sd*rng.normal(size=(n,len(keys)))*.47
                sample[0]=x0
            else:
                elites=np.array([q[1] for q in sorted(history,key=lambda v:v[0])[:max(8,n//2)]])
                mu=np.mean(elites,axis=0)
                i1=rng.integers(len(elites),size=(n,3))
                size=max(.075,.48*(1.-i/(K*1.12)))
                sample=elites[i1[:,0]]+.44*(elites[i1[:,1]]-elites[i1[:,2]])+size*sd*rng.normal(size=(n,len(keys)))
                sample[1:n//3]=mu+size*sd*rng.normal(size=(n//3-1,len(keys)))
                sample[n//3:n//2]=elites[0]+size*.62*sd*rng.normal(size=(n//2-n//3,len(keys)))
                sample[0]=mu
            for x in np.clip(sample,lo,hi):
                p={**center,**dict(zip(keys,x.tolist()))}
                score,cases=evaluate(r,p,axis,sign,T)
                history.append((score,x))
                item=dict(i=i,score=float(score),p=p,cases=cases)
                out.write(json.dumps(item,separators=(",",":"))+"\n")
                if score<best:best=score;bestc=cases
            out.flush()
            if i%5==0 or i==K-1:
                print(label,i,round(time.time()-t,1),round(best,3),*[show(v,"xf yf wf omega_rms peak_joint") for l,v in bestc],flush=True)
def leaders(path,k=2):
    with open(path,"rb") as f:return sorted([json.loads(v) for v in f if v.endswith(b"\n")],key=lambda v:v["score"])[:k]
if __name__=="__main__":
    priority()
    r=Rig()
    for item in sys.argv[1:]:
        axis,sign,seed,n,K,T=map(int,item.split(","))
        explore(r,axis,sign,seed,n,K,T)
