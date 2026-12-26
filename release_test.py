"""Compute release load and motion over several oscillator phases on the nominal dev plane."""
from endgait import *
def branch(r,law,axis,target,T=4):
    assert r.c==Condition()
    u=np.eye(3)[axis]*target
    z=copy.copy(r);d=copy.copy(r.origin);prev=r.previous.copy();loads=np.empty((round(T*1000),16))
    for i in range(round(T*HZ)):
        raw=law(observation(d,u,prev))
        params=act_law(raw,200+i);advance(r.model,d,params,STRIDE,loads,None,i*STRIDE)
        prev=raw
    z.start=packstate(d);z.origin=d;z.previous=prev;z.params=params
    return z,np.mean(loads[-2000:]**2,axis=0)
def score_one(z,prior,params,stop=2):
    d=copy.copy(z.origin);prev=z.previous.copy()
    loads=np.empty((round(stop*1000),16));s=[packstate(d)]
    for i in range(round(stop*HZ)):
        u=observation(d,[0.,0.,0.],prev)
        a=prev[TO_ROBOT]*SCALE+DEFAULT
        if params is None or not closed(a):act=z.base(u)
        elif params.get("park",False):act=park(a,rate=.23,step=.022,shoulder=.11,crouch=.042)
        else:act=park_cycle(a,u,**params)
        advance(z.model,d,act_law(act,200+i),STRIDE,loads,None,i*STRIDE)
        s.append(packstate(d));prev=act
    s=np.array(s)
    first=np.mean(loads[:2000]**2,axis=0)
    mean=(prior*10+first*2)/12.
    vals=dict(total=float(first.sum()),joint=float(first.max()),peak=float(abs(loads).max()),proxy12=float(mean.max()),
        end=float(np.linalg.norm(s[-1,:2]-s[0,:2])),away=float(np.linalg.norm(s[:,:2]-s[:1,:2],axis=1).max()),yaw=float(max(abs(s[:,5]-s[0,5]))),
        maxOmega=float(np.linalg.norm(s[:,9:12],axis=1).max()),tilt=float(np.linalg.norm(s[:,3:5],axis=1).max()),
        last=float(np.linalg.norm(s[-1,:2]-s[-51,:2])),last_w=float(abs(s[-1,5]-s[-51,5])),after=float(np.mean(loads[-1000:]**2,axis=0).sum()))
    return vals
def samples(r,fn,settings):
    return [branch(r,fn,a,t,T) for a,t,T in settings]
def assess_stop(rows,p):
    allm=[score_one(z,q,p) for z,q in rows]
    def obj(m):
        h=lambda x:max(x,0.)**2
        return (m["proxy12"]/35)**2+(m["total"]/240)**2+(m["peak"]/14)**2*.42+ (m["maxOmega"]/.5)**2*.48+(m["away"]/.036)**2*.55+(m["yaw"]/.05)**2*.45+ h((m["proxy12"]-36)/3)+h((m["total"]-260)/40)+h((m["peak"]-13)/1.8)+h((m["away"]-.035)/.012)+h((m["last"]-.024)/.007)+h((m["yaw"]-.042)/.018)+h((m["maxOmega"]-.49)/.17)
    scores=[obj(m) for m in allm]
    return float(.6*np.mean(scores)+.4*np.max(scores)),allm
def run():
    priority();r=Rig();param=settings(bank_of("trim"));fn=compile_net(param)
    settings0=[(1,.05,3.04),(1,.05,3.26),(1,.025,3.18),(2,.05,3.38)]
    cases=samples(r,fn,settings0)
    rng=np.random.default_rng(402)
    init=dict(step=.014,rate=.25,shoulder=.104,crouch=.039,lift=.055,fade=.18,advance_rate=2.,gain=.028,gw=4.,minalpha=.68)
    box=np.array([[.009,.025],[.175,.45],[.070,.128],[.02,.052],[.025,.086],[.11,.3],[1.6,3.1],[.01,.066],[1.,10.],[.25,.95]])
    u0=np.array(list(init.values()))
    span=np.ptp(box,axis=1)
    outp=P/"reports/settle.jsonl"
    hist=[]
    with outp.open("x") as dst:
        for j in range(10):
            if hist:
                elite=np.array([q[1] for q in sorted(hist,key=lambda v:v[0])[:7]])
                points=elite[rng.integers(len(elite),size=15)]+rng.normal(size=(15,len(box)))*span*(.185-.015*j)
                points[0]=elite.mean(0)
            else:points=np.vstack([u0,rng.uniform(*box.T,size=(15,len(box)))])
            for x in np.clip(points,*box.T):
                p=dict(zip(init.keys(),x.tolist()))
                value,out=assess_stop(cases,p)
                hist.append((value,x,out))
                dst.write(json.dumps(dict(score=value,p=p,cases=out))+"\n")
            dst.flush()
            sc,x,out=min(hist,key=lambda v:v[0])
            print(j,round(sc,3),*(round(max(m[k] for m in out),4) for k in "proxy12 total peak away yaw maxOmega".split()),flush=True)
if __name__=="__main__":run()
