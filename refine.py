"""Forced harmonics for independent heave, pitch, roll and yaw ripple. Flat factory geometry only."""
from coast import *
def profile(p,axis,sign):
    z={}
    z.update(rc=.006,rs=.006,pc=.017,pn=.017,tc=.005,tn=.005,fc=.36,fs=.36,jc=.003,js=.003)
    z.update(L=.0035,ls=.005,gy=.008,gw=1.4,w=.22,wc=.22,ell=.004,gx=.005,h=.003,
       vx0=.0016,yaw0=.013,k=.009,f=.05,expo=.08,yc=.0025,ys=.0025)
    if axis==2:z.update(zc=.0028,zs=.0028)
    return z
def quality(m,target,axis,T):
    d=np.eye(3)[axis]*target
    v=np.array([m['xf'],m['yf'],m['wf']])
    q=np.array([m['x'],m['y'],m['yaw']])/T
    denom=np.array([.0045,.0045,.0055])
    denom[axis]=abs(target)*.11
    def err(a):return np.sum(np.sqrt(1.+(a/denom)**2))-3.
    L=err(v-d)+.3*err(q-d)
    shake=2.2*(m["omega_rms"]/.15)**2+.40*(m['wiggle']/.025)**1.4+.3*(m["rough"]/.044)**1.4+.38*(m["peak_tilt"]/.025)**2
    pressure=.70*(m["tau2"]/115.)**2+.8*(m["peak_joint"]/32.)**2+max(0.,m["peak_joint"]-34.)**2/17.+.35*(m["ripple"]/.3)**2
    return 2*L+shake+pressure
def measure(r,p,axis,sign,T,targets):
    vals=[]
    for u in targets:
        target=sign*u
        try:
            m,v=assess(r,create(r.base,scaled(p,target)),axis,target,T)
        except ValueError:return 1.e6,[]
        score=quality(m,target,axis,T)
        if m["fall"]:score+=500.
        vals.append((score,m))
        if score>22:return score+7.,vals
    return np.mean([v[0] for v in vals])+.1*max(v[0] for v in vals),vals
def run(r,axis,sign,K=23,n=26,seed=1581,T=3):
    cm=take_best(axis,sign)
    zz=profile(cm,axis,sign)
    keys=list(zz.keys());sd=np.array(list(zz.values()))
    x0=np.array([cm.get(k,0.) for k in keys])
    rng=np.random.default_rng(seed)
    filename="trim_"+("y" if axis==1 else "w")+("pos" if sign>0 else "neg")+f"_{seed}"
    path=P/"reports"/(filename+".jsonl")
    best=1e12;e=[]
    t=time.time()
    with path.open("x",encoding="utf-8") as out:
        for i in range(K):
            if not e:
                sample=rng.standard_normal((n,len(keys)))*.36
                sample[0]=0.
                for j in range(min(n-1,20)):
                    sample[j+1]=0.;sample[j+1,j//2]=(-1)**j*.65
            else:
                elites=np.array([x[1] for x in sorted(e,key=lambda v:v[0])[:10]])
                center=elites.mean(0)
                ix=rng.integers(len(elites),size=(n,3))
                step=max(.055,.41*(1-i/K)**.8)
                sample=elites[ix[:,0]]+.49*(elites[ix[:,1]]-elites[ix[:,2]])+rng.standard_normal((n,len(keys)))*step
                sample[:n//4]=center+rng.standard_normal((n//4,len(keys)))*step*.69
                sample[n//4:n//2]=elites[0]+rng.standard_normal((n//2-n//4,len(keys)))*step*.55
                sample[0]=center
                sample[-1]=elites[0]*1.08
            for x in np.clip(sample,-2.3,2.3):
                p={**cm,**dict(zip(keys,(x0+x*sd).tolist()))}
                score,cases=measure(r,p,axis,sign,T,(.05,.05*CMD[axis]))
                score+=.018*np.dot(x,x)
                e.append((score,x))
                row=dict(i=i,score=float(score),p=p,cases=cases)
                out.write(json.dumps(row,separators=(",",":"))+"\n")
                if score<best:best=score;bestc=cases
            out.flush()
            if i%5==0 or i==K-1:
                print(filename,i,round(time.time()-t,1),round(best,2),*[show(v,"xf yf wf omega_rms peak_joint tau2") for l,v in bestc],flush=True)
if __name__=="__main__":
    priority();r=Rig()
    for opt in sys.argv[1:]:
        args=map(int,opt.split(","))
        run(r,*args)
