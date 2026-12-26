"""Development measurements from MuJoCo contact pairs."""
from probe_gait import *
def support(r,p,T=3,axis=1,fn=None):
    law=lawmake(r.base,p,T) if fn is None else fn
    d=copy.copy(r.origin);prev=r.previous.copy()
    cmd=np.eye(3)[axis]*.05
    cf=np.zeros(6)
    names={int(g):i for i,name in enumerate(("fl","fr","hl","hr")) for g in np.where(r.model.geom_bodyid==r.model.body(name+"_wheel").id)[0]}
    rows=[]
    for j in range(round(T*HZ)):
        s=observation(d,cmd,prev);prev=law(s)
        pars=act_law(prev,200+j)
        F=np.zeros((4,3))
        for t in range(STRIDE):
            advance(r.model,d,pars,1)
            for k,ct in enumerate(d.contact):
                wheel=names.get(ct.geom2)
                if wheel is None:continue
                mj.mj_contactForce(r.model,d,k,cf)
                F[wheel]+=ct.frame.reshape(3,3).T@cf[:3]/STRIDE
        rows.append(dict(F=F,pose=packstate(d),q=d.qpos[7:].reshape((4,4)).copy(),u=prev[TO_ROBOT].reshape((4,4)).copy(),wheel=np.array([d.body(n+"_wheel").xpos.copy() for n in ("fl","fr","hl","hr")])))
    return {k:np.array([q[k] for q in rows]) for k in rows[0]}
if __name__=="__main__":
    r=Rig()
    p=dict(a=.04,b=.15,front=.06,gy=.02,gw=3,w=-1.)
    z=support(r,p)
    print("step        Fz per wheel           hipx measured      vy       wz")
    for i in range(-25,0,2):
        print(i,z["F"][i,:,2].round().astype(int),np.round(z["q"][i,:,0],3),np.round(z['pose'][i,[7,11]],3))
    print(np.round(z["F"][-50:].mean(0),2),np.round(z["wheel"][-50:,:,2].max(0)-.081,4))
