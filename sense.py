"""Estimate contact motion from standard observation channels in the development set."""
from rig import *
LR=np.array([1.,-1.,1.,-1.]);FB=np.array([1.,1.,-1.,-1.]);DD=LR*FB
def components(obs):
    n=obs.shape[:-1]
    q=obs[...,9:21].astype(float).reshape(n+(4,3))+DEFAULT.reshape((4,4))[:,:3]
    dq=20.*obs[...,25:37].astype(float).reshape(n+(4,3))
    wheels=20.*obs[...,37:41]
    act=(obs[...,41:][...,TO_ROBOT]*SCALE+DEFAULT).reshape(n+(4,4))
    om=4.*obs[...,:3]
    cp=-(act[...,2]@LR)/.32
    sp=((act[...,1]@LR)/4-.04*cp)/.01
    return q,dq,wheels,act,om,cp,sp
def features(obs):
    q,dq,wheel,a,om,c,s=components(obs)
    qx,hip,k=[q[...,j] for j in range(3)]
    vx,vh,vk=[dq[...,j] for j in range(3)]
    wx,wy,wz=[om[...,j:j+1] for j in range(3)]
    tx,th,tk=[80.*(a[...,j]-q[...,j])-2.*dq[...,j] for j in range(3)]
    tw=.8*(a[...,3]-wheel)
    length=.18*(np.cos(hip)+np.cos(hip+k))
    dx=.18*(np.sin(hip)+np.sin(hip+k))
    vz=.18*(np.sin(hip)*vh+np.sin(hip+k)*(vh+vk))
    dz=.124*LR*np.sin(qx)+length*np.cos(qx)+.081
    dy=.124*LR*np.cos(qx)-length*np.sin(qx)
    py=dz*(vx-wx)-vz*np.sin(qx)-wz*(.2277*FB+dx)
    px=-(.18*(np.cos(hip)*vh+np.cos(hip+k)*(vh+vk))+.081*(vh+vk+wheel))+wy*dz+wz*(.0574*LR+dy)
    # Vertical contact from torque at the folding knee, eliminating fore-aft force to first order.
    vertical=-(tk-.5*(th+tw))*FB/np.maximum(.009,.18*np.sin(.5*k)*FB)
    f0=np.clip(vertical,0.,140.)
    f1=np.minimum(2.,np.maximum(0.,1.+np.expand_dims(c,-1)*DD))
    f3=np.maximum(0.,1.5*np.expand_dims(c,-1)*DD+.5)
    f2=np.maximum(0.,-tx*LR/.125)
    def avg(a,w):return (a*w).sum(-1)/(np.maximum(w.sum(-1),1.))
    z=dict(rawy=py.mean(-1),dy=avg(py,f0),sy=avg(py,f1),xy=avg(py,f2),sy3=avg(py,f3),dx=avg(px,f0),sx=avg(px,f1),w=om[...,2],
        kz=vertical.sum(-1),kabs=f0.sum(-1),loadx=f2.sum(-1),tilt=om[...,1],roll=om[...,0],
        tx=tx@DD*.25,cross=py@DD*.25,vbar=px.sum(-1)*.25,kbar=.25*k@FB,kref=.25*a[...,2]@FB)
    for name,arr in zip(("hx","hy","kn","vhx","vhy","vkn","ww","tx","th","tk","tw","height","py","px","fi"),(qx,hip,k,vx,vh,vk,wheel,tx,th,tk,tw,dz,py,px,f0)):
        for side,vec in zip(("all","lr","fb","diag"),(np.ones(4),LR,FB,DD)):
            v=(arr@vec)*.25
            key=name+"_"+side
            z[key]=v;z[key+"_c"]=v*c;z[key+"_s"]=v*s;z[key+"_abs"]=abs(v)
    return z
def load(axis="y"):
    z=np.load(P/"reports"/("training_"+axis+".npz"))
    return z,features(z["obs"])
def stats(axis):
    ds,x=load(axis);y=ds["vel"];g=ds["meta"]
    vals=y.mean(axis=1)[:,1 if axis=="y" else 2]
    known=~(ds["m"][:,-1]>0)
    out=[]
    for k,v in x.items():
        m=v[known].mean(axis=1);y0=vals[known]
        s=np.std(m)
        if s<1.e-8:continue
        corr=np.corrcoef(m,y0)[0,1];ratio=np.std(y0)*corr/s
        out.append((-abs(corr),k,round(float(corr),4),float(ratio),float(y0.mean()-m.mean()*ratio)))
    print(axis,known.sum(),[(k,corr) for _,k,corr,*v in sorted(out)[:11]],"simple",[(k,corr) for _,k,corr,*v in out if k in ("rawy","dy","sy","xy","sy3")])
    for typ in range(6):
        j=(g[:,0]==typ)&(g[:,3]==.05)&(g[:,4]==.29)
        i=np.where(j)[0][0];print(typ,*np.round([vals[i]]+[x[k][i].mean() for k in ("dy","sy","sy3","dx","sx","kz","loadx","kbar")],4))
if __name__=="__main__":
    for axis in ["y","w"]:stats(axis)
