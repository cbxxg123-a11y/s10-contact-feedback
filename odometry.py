"""Low-speed simulated body velocity from compliance and local contact kinematics, one observation only."""
from stance import *
def infer(s,a):
    q=s[9:21].reshape(4,3)+DEFAULT.reshape(4,4)[:,:3]
    dq=20.*s[25:37].astype(float).reshape(4,3)
    wheels=20.*s[37:41].astype(float);act=a.reshape(4,4)
    x,h,k=q.T;dx,dh,dk=dq.T;wx,wy,wz=4.*s[:3]
    th=80.*(act[:,1]-h)-2.*dh
    tk=80.*(act[:,2]-k)-2.*dk
    tw=.8*(act[:,3]-wheels)
    ch=np.cos(h);ct=np.cos(h+k);sh=np.sin(h);st=np.sin(h+k)
    length=.18*(ch+ct)
    off=.18*(sh+st)
    vert=.18*(sh*dh+st*(dh+dk))
    cs=np.cos(x);sn=np.sin(x)
    dz=.124*LR*sn+length*cs+.081
    dy=.124*LR*cs-length*sn
    py=dz*(dx-wx)-vert*sn-wz*(.2277*FB+off)
    px=-(.18*(ch*dh+ct*(dh+dk))+.081*(dh+dk+wheels))+wy*dz+wz*(.0574*LR+dy)
    force=-(tk-.5*(th+tw))*FB/np.maximum(.009,.18*np.sin(.5*k)*FB)
    load=np.clip(force,0.,140.)
    tot=max(1.,load.sum())
    return float(load.dot(px)/tot),float(load.dot(py)/tot),float(wz),float(force.sum())
def adapt(s,a,k0,kkprev,eta=3.,leak=.08,ff=0.,rate=.05,cap=.018,lower=.16,upper=.57,**ignored):
    vx,vy,yaw,weight=infer(s,a)
    x,y,w=map(float,s[6:9])
    isturn=abs(w)>abs(y)
    err=(abs(w)-math.copysign(1.,w)*yaw) if isturn else abs(y)-math.copysign(1.,y)*vy
    pressure=max(-30.,min(60.,weight-125.))
    dd=.02*(eta*err+leak*(k0-kkprev)+ff*pressure)
    k=max(lower,min(upper,kkprev+max(-cap,min(cap,dd))))
    prev_x=-.081*.25*a[3::4].sum()
    x2=prev_x+rate*max(-.15,min(.15,x-vx))+.006*(x-prev_x)
    x2=max(x-.060,min(x+.060,x2))
    return k,-x2/.081
def enhance(net,p,gains,angle=0.):
    import orbit
    open_loop=orbit.create(net,p)
    def ctrl(s):
        if not np.any(s[6:9]):return net(s)
        a=s[41:][TO_ROBOT]*SCALE+DEFAULT
        cp,sp=orbit.phase(a,.08,.01)
        if not .994<math.hypot(cp,sp)<1.005:return open_loop(s)
        kold=.25*a[2::4].dot(FB)
        q=adapt(s,a,p["k"],kold,**gains)
        k,x=q
        # Evaluate the nominal steady harmonic modes without re-running the entry ramp.
        f=s.copy();last=a.copy()
        last[2::4]+=(p["k"]-kold)*FB
        f[41:]=((last-DEFAULT)/SCALE)[PER]
        raw=open_loop(f);z=raw[TO_ROBOT]*SCALE+DEFAULT
        r=.25*z[2::4].dot(FB)
        z[2::4]+=(k-r)*FB
        z[1::4]-=.5*(k-r)*FB
        z[3::4]+=x-.25*z[3::4].sum()
        if gains.get("amp",0.):
            c,sn=orbit.phase(z,.08,.01)
            g=min(1.55,(abs(float(s[7]))+abs(float(s[8])))/.05)**p["expo"]
            delta=np.clip(gains["amp"]*(k-p["k"])/max(.53,g),-.5,.92)
            z[::4]+=delta*((p["yc"]*c+p["ys"]*sn)*DIAG+(p["zc"]*c+p["zs"]*sn)*LR)
        return ((z-DEFAULT)/SCALE)[PER].astype(np.float32)
    return ctrl
