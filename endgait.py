"""Taper one last load transfer while returning the knee centre to the native range."""
from draft import *
def park_cycle(a,sensor,step=.018,rate=.25,shoulder=.102,crouch=.039,lift=.045,fade=.18,advance_rate=2.,gain=.023,gw=4.,minalpha=.85):
    cp,sp=phase(a,.08,.01);r=math.hypot(cp,sp)
    if r<.03 or r>1.1:return park(a,rate,step,shoulder,crouch)
    pre=.25*a[2::4].dot(FB);k=min(.611,pre+step)
    nr=min(1.,max(0.,(.6-k)/fade))*min(1.,r)
    nr=max(nr,min(1.,max(0.,(.6-k)/fade))*minalpha) if r>.16 else nr
    omega=advance_rate*math.tau/50;C=math.cos(omega);S=math.sin(omega)
    c=(C*cp-S*sp)*nr/r;s=(S*cp+C*sp)*nr/r
    target=np.empty(16)
    u=(a[::4]-.25*a[::4].dot(FB)*FB)*(1.-rate)+shoulder*rate*LR
    target[::4]=u+FB*(lift*c-gain*sensor[2]*4.)
    target[1::4]=(-.5*k-crouch)*FB+(.04*c+.01*s)*LR
    target[2::4]=k*FB-.08*c*LR
    target[3::4]=np.mean(a[3::4])*.55+LR*(-1.4*s-.6*c-np.clip(gw*sensor[2]*4*.18/.081,-1.,1.))
    return ((target-DEFAULT)/SCALE)[PER].astype(np.float32)
def testend(r,law,a,T,stop=3,**p):
    def wrap(s):
        if s[6:9].any():return law(s)
        old=s[41:][TO_ROBOT]*SCALE+DEFAULT
        if closed(old):return park_cycle(old,s,**p)
        return r.base(s)
    m,v=assess(r,wrap,a,.05,T,stop,True)
    n=round(T*50);s=v["s"][n:];loads=v["loads"][n*20:]
    h=heat(loads[:2000]);q=heat(loads[-1000:]);allheat=heat(v["loads"])
    return np.array([h["tau2"],h["peak_joint"],max(abs(loads).max(),0),q["tau2"],
         np.max(np.linalg.norm(s[:,:2]-s[0,:2],axis=1)),np.max(abs(s[:,5]-s[0,5])),np.max(np.linalg.norm(s[:,9:12],axis=1)),max(np.linalg.norm(s[:,3:5],axis=1))])
if __name__=="__main__":
    priority();r=Rig();z=settings(bank_of());law=compile_net(z)
    for axis in [1,2]:
        for step in [.013,.018,.023]:
            for lift in [.025,.045,.06]:
                vals=np.stack([testend(r,law,axis,T,step=step,lift=lift) for T in [2.80,3.,3.16]])
                print(axis,step,lift,*np.round(vals.max(0),4),flush=True)
