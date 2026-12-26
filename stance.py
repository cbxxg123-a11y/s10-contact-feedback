"""Development only: symmetry and low-speed continuous translation, no hardware."""
from rig import *
LR=np.array([1.,-1.,1.,-1.])
FB=np.array([1.,1.,-1.,-1.])
DIAG=LR*FB
def targets(hip=.07,knee=.44,center=0.,bias=0.,roll=0.,vx=.05,turn=0.):
    arr=np.empty((4,4))
    arr[:,0]=hip*LR+roll
    arr[:,1]=(-.5*knee+center)*FB+bias
    arr[:,2]=knee*FB
    arr[:,3]=-(vx-LR*.17*turn)/.081
    return ((arr.reshape(-1)-DEFAULT)/SCALE)[PER]
def filter_pose(origin,goal,alpha=.12,alpha_v=.18):
    class Pose:
        def __call__(self,s):
            if not np.any(s[6:9]):return origin(s)
            a=s[-16:]
            return (a+(goal-a)*np.array([alpha]*12+[alpha_v]*4)).astype(np.float32)
    return Pose()
def bench(r,law,u,T=4,off=0):
    info=r.run(law,constant(u,T,off),log=True,detail=True)
    axis=int(np.argmax(np.abs(u)))
    m=summarize(info,T,axis,u[axis])
    p=rel(info["s"]);N=round(T*50)
    end=(p[N]-p[N//2])/(T/2)
    return m,end,info
def small(m,end,info):
    return [*np.round(end,4),round(m["tau2"],1),round(m["peak_joint"],1),round(m["omega_rms"],3),round(m["peak_tilt"],4),
        *np.round(info["s"][-1,2:5],3)]
if __name__=="__main__":
    r=Rig()
    for hip,knee in [(.09,.61),(.09,.42),(.07,.4),(.07,.3),(.07,.18),(.06,.07),(.04,.25),(.1,.3),(.15,.3),(.18,.3),(.21,.3),(.22,.15)]:
        goal=targets(hip,knee)
        m,e,q=bench(r,filter_pose(r.base,goal),[.05,0,0])
        print(hip,knee," ".join(map(str,small(m,e,q))),flush=True)
    print("loads",np.round(np.mean(q["loads"][-1200:],axis=0),2))
    print("angles",np.round(q["obs"][-1,9:21]+DEFAULT[PER[:12]],3))
