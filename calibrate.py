"""Second-generation development data. All original v1 test conditions used here are now development only."""
from contender import *
from suite import *
def grids(base):
    return [Condition(),Condition(friction=.64),Condition(friction=1.32),Condition(mass=2.),Condition(mass=4.),
      Condition(mass=1.5,friction=.8,delay=5,sensor=True,damping=.01)]
def series(r,axis,p,u,k,T=4):
    z={**config(axis),**p,"k":k}
    law=create(r.base,scaled(z,u))
    m,v=assess(r,law,axis,u,T,0,True)
    s=v["s"];co=np.cos(s[:-1,5]);sn=np.sin(s[:-1,5])
    a=s[:-1,6:9].copy()
    a[:,0]=co*s[:-1,6]+sn*s[:-1,7]
    a[:,1]=co*s[:-1,7]-sn*s[:-1,6]
    a[:,2]=s[:-1,11]
    return np.r_[m["xf"],m["yf"],m["wf"],a[75:].mean(0),m["omega_rms"],m["peak_joint"],m["tau2"],m["peak_tilt"],m["fall"]],v["obs"][75:],a[75:]
def main(axis):
    priority()
    kinematics=policy()["bank"]["left" if axis==1 else "ccw"]
    conds=grids(None);xs=[];ys=[];zs=[];meta=[]
    speeds=[.025,.0375,.05,.065] if axis==1 else [.0225,.03,.05,.065]
    b=net();base=plant(Condition())
    start=time.time()
    for j,c in enumerate(conds):
        r=Rig(c,b,base)
        for u in speeds:
            for k in (.17,.21,.25,.29,.33,.37,.41,.45,.49,.53,.57):
                m,x,y=series(r,axis,kinematics,u,k)
                xs.append(x);ys.append(y);zs.append(m)
                meta.append([j,c.mass,c.friction,u,k])
        print(axis,j,round(time.time()-start,1),flush=True)
    f=P/"reports"/("training_"+AXES[axis]+".npz")
    if f.exists():raise FileExistsError(f)
    np.savez_compressed(f,obs=np.array(xs),vel=np.array(ys),m=np.array(zs),meta=np.array(meta))
if __name__=="__main__":main(int(sys.argv[1]))
