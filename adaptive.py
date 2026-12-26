"""Simulation-only v2 controller. Uses measured motion of loaded wheels, no state beyond last action.
No input from truth velocities, world coordinates, payload, material, contact list or time.
"""
from compose import *
from pathlib import Path
from rig import frozen_json
ONES=[1.,1.,1.,1.]
def estimate(g,t,old):
    x,y,k,w=old
    xj=t.at([9,12,15,18])+.05*np.array(LR)
    hj=t.at([10,13,16,19])-.35*np.array(FB)
    kj=t.at([11,14,17,20])+.65*np.array(FB)
    dx=t.at([25,28,31,34])*20.
    dh=t.at([26,29,32,35])*20.
    dk=t.at([27,30,33,36])*20.
    wheel=t.at([37,38,39,40])*20.
    wx,wy,wz=[t.at(j)*4. for j in range(3)]
    sh=g.op("Sin",hj);ch=g.op("Cos",hj)
    st=g.op("Sin",hj+kj);ct=g.op("Cos",hj+kj)
    sn=g.op("Sin",xj);cs=g.op("Cos",xj)
    length=.18*(ch+ct);off=.18*(sh+st)
    vertical=.18*(sh*dh+st*(dh+dk))
    dz=.124*sn*LR+length*cs+.081
    dy=.124*cs*LR-length*sn
    px=-(.18*(ch*dh+ct*(dh+dk))+.081*(dh+dk+wheel))+wy*dz+wz*(dy+.0574*np.array(LR))
    py=dz*(dx-wx)-vertical*sn-wz*(off+.2277*np.array(FB))
    # Estimate relative normal forces with a residual after cancelling horizontal wheel moment.
    th=80.*(y-hj)-2.*dh
    tk=80.*(k-kj)-2.*dk
    tw=.8*(w-wheel)
    force=-(tk-.5*(th+tw))*FB/g.high(.009,.18*g.op("Sin",.5*kj)*FB)
    load=force.clip(0.,140.)
    return (load*px).dot(ONES)/g.high(1.,load.dot(ONES)),(load*py).dot(ONES)/g.high(1.,load.dot(ONES)),wz
def feedback(g,obs,old,pre,params):
    hx,hy,knee,wheel=old
    ux,uy,uz=(obs.at(i) for i in (6,7,8))
    p,mag=coefficients(g,params,uy,uz)
    c0=-knee.dot(LR)*.25/params["b"]
    s0=(hy.dot(LR)*.25-.04*c0)/params["ps"]
    r2=c0*c0+s0*s0
    tracking=(r2>.994**2)&(r2<1.005**2)&(mag>.0178)
    nominal=slow(g,obs,params,old,g.where(tracking,p["k"],pre))
    detect_x,detect_y,detect_w=estimate(g,obs,old)
    turn=abs(uz)>abs(uy)
    def field(name):return g.where(turn,params["tracking"]["turn"][name],params["tracking"]["side"][name])
    side_err=abs(uy)-g.where(uy<0.,-detect_y,detect_y)
    turn_err=abs(uz)-g.where(uz<0.,-detect_w,detect_w)
    err=g.where(turn,turn_err,side_err)
    step=.02*(field("eta")*err+field("leak")*(p["k"]-pre))
    k=g.high(.16,g.low(field("upper"),pre+g.low(field("cap"),g.high(-field("cap"),step))))
    xprev=-.081*.25*wheel.dot(ONES)
    xp=xprev+field("rate")*(ux-detect_x).clip(-.15,.15)+.006*(ux-xprev)
    xx=-g.high(ux-.06,g.low(ux+.06,xp))/.081
    arr=nominal.at(TO_ROBOT)*SCALE+DEFAULT
    x,y,j,w=(arr.at(np.arange(i,16,4)) for i in range(4))
    c=-j.dot(LR)*.25/params["b"]
    s=(y.dot(LR)*.25-.04*c)/params["ps"]
    diff=k-p["k"]
    gain=g.op("Pow",(mag/.05).clip(0.,1.55),p["expo"])
    swing=(field("amp")*diff/g.high(.53,gain)).clip(-.5,.92)
    x=x+swing*((p["yc"]*c+p["ys"]*s)*DIAG+(p["zc"]*c+p["zs"]*s)*LR)
    j=j+diff*FB;y=y-.5*diff*FB;w=w+(xx-.25*w.dot(ONES))
    return g.where(tracking,encoded(g,x,y,j,w),nominal)
def build_v2(params,base=BASE):
    if sha(base)!=REF_HASH:raise ValueError("unrecognised source policy")
    m=onnx.load(str(base))
    assert len(m.graph.node)==7 and m.graph.node[-1].output[0]=="actions"
    assert m.opset_import[0].version==18 and m.ir_version==10
    m.graph.node[-1].output[0]="stock_actions"
    g=Graph(m);obs=T(g,"obs");stock=T(g,"stock_actions")
    old=decode(g,obs);h,y,k,w=old;pre=.25*k.dot(FB)
    err=abs(k.dot(DIAG))+abs((y+.5*k).dot(ONES))+abs(w.at(0)-w.at(2))+abs(w.at(1)-w.at(3))
    was=(pre>.11)&(pre<.595)&(err<.00005)
    speed=g.high(abs(obs.at(6)),abs(obs.at(7)),abs(obs.at(8)))
    upright=(obs.at(5)<-.94)&(g.high(abs(obs.at(0)),abs(obs.at(1)),abs(obs.at(2)))<.58)
    begin=(speed>.006)&(speed<.085);keep=was&(speed>.004)&(speed<.098)
    low=feedback(g,obs,old,pre,params)
    finish=park(g,old,pre,**params["park"])
    cp=-.25*k.dot(LR)/params["b"];sp=(.25*y.dot(LR)-.04*cp)/params["ps"]
    finish=g.where((cp*cp+sp*sp)>.0009,coast(g,obs,old,pre,**params["coast"]),finish)
    post=g.where((speed<.0061)&was&upright,finish,stock)
    g.op("Where",(begin|keep)&upright,low,post,output="actions")
    m.graph.name="s10_contact_feedback_simulation_only"
    m.doc_string="Simulation research only. Original manufacturer MLP plus bounded low speed targets, odometry and brief release transfer. Hardware safety not assessed."
    m.producer_name="wheel_lab";m.producer_version="2.0"
    onnx.checker.check_model(m,full_check=True)
    return m
def bytes_v2(params,base=BASE):
    return build_v2(params,base).SerializeToString(deterministic=True)
if __name__=="__main__":
    import sys
    if len(sys.argv)!=3:raise SystemExit("python adaptive.py path/to/parameters.json path/to/new-file.onnx")
    params=json.loads(Path(sys.argv[1]).read_bytes())
    payload=bytes_v2(params);f=Path(sys.argv[2])
    if f.exists() and f.read_bytes()!=payload:raise FileExistsError(f)
    if not f.exists():f.write_bytes(payload)
    print(f.name,len(payload),sha(f))
