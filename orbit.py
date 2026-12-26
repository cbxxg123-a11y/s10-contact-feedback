"""Analytic target oscillator in actuator coordinates. No counter or off-policy state."""
from stance import *
from probe_gait import show
def config(axis=1,neg=False):
    p=dict(h=.03,k=.27,b=.08,ps=.010,L=.064,ls=0.,f=2.,gy=.03,gw=5.,w=-1.,wc=-.67,
          yc=.021,ys=.0135,zc=0.,zs=0.,yaw0=0.,vx0=0.,ell=0.,gx=0.,kfb=0.,yc0=0.,gyint=0.,damp=.18)
    if axis==2:
        p.update(k=.247,L=.054,yc=0.,ys=0.,zc=.021,zs=.0135)
    if neg:
        p.update(yc=-p["yc"],ys=-p["ys"],zc=-p["zc"],zs=-p["zs"])
    return p
def phase(a,b,ps):
    ck=-.25*np.dot(a[2::4],LR)/b
    sk=(.25*np.dot(a[1::4],LR)-.5*b*ck)/ps
    return ck,sk
def create(base,p):
    h,k,b,ps,L,ls,f,gy,gw,w,wc,yc,ys,zc,zs,yaw0,vx0,ell,gx,kfb,yc0,gyint,damp=(p[u] for u in "h k b ps L ls f gy gw w wc yc ys zc zs yaw0 vx0 ell gx kfb yc0 gyint damp".split())
    C=math.cos(2*math.pi*f/HZ);S=math.sin(2*math.pi*f/HZ)
    rc,rs,pc,pn,tc,tn,fc,fs,jc,js=(p.get(k,0.) for k in "rc rs pc pn tc tn fc fs jc js".split())
    trim=any((rc,rs,pc,pn,tc,tn,fc,fs,jc,js))
    ki=p.get("ki",0.);leak=p.get("leak",.007);sat=p.get("sat",.28)
    def fn(obs):
        if not np.any(obs[6:9]):return base(obs)
        a=obs[-16:][TO_ROBOT]*SCALE+DEFAULT
        kkprev=.25*np.dot(a[2::4],FB)
        kk=max(.13,min(.76,kkprev))*.85+.15*k
        ramp=max(.0,min(1.,(kk-k)/(.62-k)))
        hh=h+(.105-h)*ramp
        cp,sp=phase(a,b,ps); radius=math.hypot(cp,sp)
        if radius<.03:cp=1.;sp=0.;den=1.
        else:den=radius
        ux,uy,uz=map(float,obs[6:9])
        aim=min(1.,max(abs(uy),abs(uz))/.018)
        nr=min(1.,max(0.,(1-ramp)**2),max(min(aim,radius+.075),radius-.11) if radius<1.05 else .08)
        c=(cp*C-sp*S)*nr/den; s=(sp*C+cp*S)*nr/den
        if not aim:c=s=0.
        wz=float(obs[2])*4.-uz
        val=float(.25*np.dot(a[0::4],FB))-L*cp-ls*sp
        steer=(1-damp)*val-gyint*.02*wz
        steer=max(-.025,min(.025,steer)) if gyint else 0.
        arr=np.empty(16)
        arr[::4]=hh*LR+(ell-gx*4.*float(obs[0])) + (yc*c+ys*s+yc0)*DIAG+(zc*c+zs*s)*LR+(L*c+ls*s-max(-.035,min(.035,gy*wz))+steer)*FB
        arr[1::4]=(-kk*.5-.044*ramp)*FB+(.5*b*c+ps*s)*LR
        arr[2::4]=kk*FB-b*c*LR
        old=.25*a[3::4].sum()
        xx=old*.78-.22*(ux+vx0)/.081
        feed=0.
        if ki and .995<radius<1.005 and gy>.01:
            cp3=cp**3-3*cp*sp*sp;sp3=3*cp*cp*sp-sp**3
            before=(L*cp+ls*sp+tc*cp3+tn*sp3-.25*a[::4].dot(FB))/gy
            oldw=.25*a[3::4].dot(LR)-(w*sp+wc*cp+fc*cp3+fs*sp3)
            last=(.081/.18)*oldw-(uz+yaw0)+max(-.8,min(.8,gw*before))
            feed=min(sat,max(-sat,(1.-leak)*last-ki*.02*wz))
        arr[3::4]=xx+LR*(.18/.081*(uz+yaw0+feed-max(-.8,min(.8,gw*wz)))+w*s+wc*c)
        if trim:
            c2=c*c-s*s;s2=2*c*s;c3=c2*c-s2*s;s3=s2*c+c2*s
            roll=rc*c2+rs*s2;pitch=pc*c+pn*s;twist=tc*c3+tn*s3
            arr[::4]+=roll+twist*FB+(jc*c3+js*s3)*DIAG
            arr[1::4]-=.5*pitch
            arr[2::4]+=pitch
            arr[3::4]+=(fc*c3+fs*s3)*LR
        return ((arr-DEFAULT)/SCALE)[PER].astype(np.float32)
    return fn
def assess(r,fn,axis=1,target=.05,T=3,stop=0,record=False):
    u=np.eye(3)[axis]*target
    v=r.run(fn,constant(u,T,stop),detail=record)
    m=summarize(v,T,axis,target)
    N=int(T*50)
    tr=rel(v["s"][:N+1])
    dt=max(0,N-2*HZ)
    m["x2"],m["y2"],m["w2"]=(tr[N]-tr[dt])/((N-dt)/50)
    t=np.arange(dt,N+1)/50
    a=tr[dt:]
    line=np.column_stack([t,np.ones(len(t))])
    fit=np.linalg.lstsq(line,a,rcond=None)[0]
    e=a-line@fit
    m["xf"],m["yf"],m["wf"]=fit[0]
    m["wiggle"]=float(np.ptp(e[:,2]))
    m["rough"]=float(np.std(v["s"][dt:N+1,6:8],axis=0).sum())
    return m,v
def preview(r,axis,p,target=.05,T=10,stop=2):
    m,v=assess(r,create(r.base,p),axis,target,T,stop,True)
    print(axis,target,show(m,"x y yaw xf yf wf stop_xy stop_yaw omega_rms tau2 peak_joint peak_torque"),m["passed"],flush=True)
if __name__=="__main__":
    r=Rig()
    for axis in [1,2]:
        for val in [.05,.05*CMD[axis],-.05]:
            p=config(axis,val<0)
            scale=abs(val/.05)
            for a in ["yc","ys","zc","zs"]:p[a]*=scale
            preview(r,axis,p,val)
