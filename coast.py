"""Stop transition for low-speed commands in simulation. Regular zero inputs pass unchanged."""
from select_flat import *
def closed(a):
    # Target state from our orbit has exact mirror symmetry in knee pitch and left/right wheel pairs.
    v=a[2::4];w=a[3::4]
    knee=float(.25*np.dot(v,FB))
    err=abs(np.dot(v,DIAG))+abs((a[1::4]+.5*v).sum())+abs(w[0]-w[2])+abs(w[1]-w[3])
    return knee>.11 and knee<.595 and err<.00005
def park(a,rate=.19,step=.03,shoulder=.10,crouch=.036):
    ar=np.empty(16)
    pre=.25*np.dot(a[2::4],FB);goal=min(.611,pre+step)
    ar[::4]=a[::4]*(1-rate)+rate*shoulder*LR
    ar[2::4]=goal*FB+(1-rate)*(a[2::4]-pre*FB)
    ar[1::4]=-.5*goal*FB+(1.-rate)*(a[1::4]+.5*pre*FB)-rate*crouch*FB
    ar[3::4]=a[3::4]*(1-rate*1.8)
    return ((ar-DEFAULT)/SCALE)[PER].astype(np.float32)
def law_park(fn,**kwargs):
    def out(obs):
        a=obs[41:][TO_ROBOT]*SCALE+DEFAULT
        if max(abs(obs[6:9]))<.006 and closed(a):return park(a,**kwargs)
        return fn(obs)
    return out
def take_best(axis,sign=1):
    path=next((P/"reports").glob("scan_"+("y" if axis==1 else "w")+("pos" if sign>0 else "neg")+"*"))
    return leaders(path,1)[0]["p"]
def checkstop(r,law,axis,T=3,stop=2):
    m,v=assess(r,law,axis,.05,T,stop,True)
    steps=round(T*HZ);loads=v["loads"][steps*STRIDE:]
    h=heat(loads)
    d=v["s"][steps:]
    tilt=np.linalg.norm(d[:,3:5],axis=1)
    return np.array([h['tau2'],h['peak_joint'],abs(loads).max(),np.linalg.norm(d[-1,:2]-d[0,:2]),abs(d[-1,5]-d[0,5]),m["stop_xy"],max(tilt),max(np.linalg.norm(d[:,9:12],axis=1))])
if __name__=="__main__":
    priority()
    r=Rig()
    for axis in [1,2]:
        p=take_best(axis)
        fn=create(r.base,p)
        for rate,step,h,d in [(0,0,0,0),(.19,.03,.10,.036),(.28,.025,.09,.025),(.23,.022,.11,.042),(.33,.024,.07,.02),(.14,.022,.08,.04),(.18,.014,.09,.04)]:
            output=fn if not rate else law_park(fn,rate=rate,step=step,shoulder=h,crouch=d)
            a=np.array([checkstop(r,output,axis,T,2) for T in (2.86,3.12,3.26)])
            print(axis, rate,step,' '.join(map(str,a.max(0).round(4))),flush=True)
