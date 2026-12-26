"""Development stimulus for testing a hypothesized ground-contact gait in the offline rig."""
from stance import *
def harmonic(phase,axis,h=.052,k=.46,ax=.02,lift=.055,ph=0.,roll=0.,vf=0.,turn=0.,off=0.,hshift=0.,ratio=.5,pitch=0.,bias=0.,k2=0.,phase2=0.,front=0.,frontp=0.,liftx=0.):
    a=phase
    sy=ax*math.sin(a+ph)
    b=lift*math.cos(a)
    signs=DIAG if axis==1 else LR
    arr=np.empty((4,4))
    arr[:,0]=h*LR+roll+sy*signs + hshift*DIAG*math.cos(a)+front*FB*math.cos(a+frontp)
    arr[:,2]=k*FB-b*LR+k2*math.sin(2*a+phase2)*FB+liftx*math.sin(a)*np.ones(4)
    arr[:,1]=-k*FB/2 + b*LR*ratio + pitch + bias*FB
    arr[:,3]=-(vf-LR*.18*turn+off*DIAG*math.sin(a))/.081
    return ((arr.reshape(-1)-DEFAULT)/SCALE)[PER]
def oscillator(base,axis,f=2.,ramp=.36,**params):
    class Lab:
        tick=0
        def __call__(self,s):
            if not np.any(s[6:9]):return base(s)
            if self.tick==0:self.origin=s[-16:].copy()
            a=2*math.pi*self.tick*f/HZ
            weight=min((self.tick+1)/(ramp*HZ),1.) if ramp>0 else 1.
            self.tick+=1
            goal=harmonic(a,axis,**params)
            return (self.origin*(1-weight)+goal*weight).astype(np.float32)
    return Lab()
def devtest(r,axis,params,T=4,stop=0,goal=.05):
    law=oscillator(r.base,axis,**params); u=np.eye(3)[axis]*goal
    return bench(r,law,u,T,stop)
if __name__=="__main__":
    r=Rig()
    for axis in (1,2):
        for a,b in [(0,.05),(.02,.02),(.02,.05),(.02,.08),(.02,.13),(.04,.05),(.04,.09),(.06,.1),(-.03,.065)]:
            params=dict(ax=a if axis==1 else a*.2277,lift=b,turn=.05 if axis==2 else 0.)
            m,e,q=devtest(r,axis,params)
            print(axis,a,b," ".join(map(str,small(m,e,q))),flush=True)
