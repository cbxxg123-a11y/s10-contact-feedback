"""Build a standalone, simulation-only test graph over the unmodified manufacturer core.
The policy state is the previous target vector that the stock interface already supplies.
There is no system clock, inference hook, sensor override or external state.
"""
from __future__ import annotations
from rig import BASE, PER, TO_ROBOT, DEFAULT, SCALE, P, np, sha
import json, math
import onnx
from onnx import helper, numpy_helper
REF_HASH="92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d"
ORDER=("roll","left","right","ccw","cw")
COLS="h k L ls f gy gw w wc yc ys zc zs yaw0 vx0 ell gx expo rc rs pc pn tc tn fc fs jc js ki".split()
LR=[1.,-1.,1.,-1.]
FB=[1.,1.,-1.,-1.]
DIAG=[1.,-1.,-1.,1.]
class T:
    def __init__(self,g,name):self.g=g;self.name=name
    def __add__(self,o):return self.g.op("Add",self,o)
    __radd__=__add__
    def __sub__(self,o):return self.g.op("Sub",self,o)
    def __rsub__(self,o):return self.g.op("Sub",o,self)
    def __mul__(self,o):return self.g.op("Mul",self,o)
    __rmul__=__mul__
    def __truediv__(self,o):return self.g.op("Div",self,o)
    def __neg__(self):return self.g.op("Neg",self)
    def __abs__(self):return self.g.op("Abs",self)
    def __gt__(self,o):return self.g.op("Greater",self,o)
    def __lt__(self,o):return self.g.op("Less",self,o)
    def __and__(self,o):return self.g.op("And",self,o)
    def __or__(self,o):return self.g.op("Or",self,o)
    def clip(self,a,b):return self.g.op("Clip",self,a,b)
    def mm(self,mat):return self.g.op("MatMul",self,mat)
    def dot(self,vec):return self.mm(np.asarray(vec).reshape((-1,1)))
    def at(self,index):
        code=self.g.constant(np.atleast_1d(index),np.int64)
        return self.g.op("Gather",self,code,axis=1)
class Graph:
    def __init__(self,model):
        self.m=model;self.i=0;self.arrays={}
    def constant(self,z,t=np.float32):
        if isinstance(z,T):return z
        a=np.asarray(z,dtype=t);key=(a.dtype.str,a.shape,a.tobytes())
        if key in self.arrays:return self.arrays[key]
        name="lc"+str(len(self.arrays))
        self.m.graph.initializer.append(numpy_helper.from_array(a,name))
        self.arrays[key]=T(self,name)
        return self.arrays[key]
    def op(self,kind,*x,output=None,**kw):
        self.i+=1
        name=f"low_{self.i:04d}_{kind}"
        self.m.graph.node.append(helper.make_node(kind,[self.constant(z).name for z in x],[output or name],name=name,**kw))
        return T(self,output or name)
    def where(self,m,a,b):return self.op("Where",m,a,b)
    def cat(self,*xs):return self.op("Concat",*xs,axis=1)
    def high(self,*xs):return self.op("Max",*xs)
    def low(self,*xs):return self.op("Min",*xs)
def encoded(g,h,y,k,w):
    # Grouped targets in physical units, then published as the standard 12+4 actions.
    regroup=[j*4+i for i in range(4) for j in range(4)]
    target=g.cat(h,y,k,w).at(np.asarray(regroup)[PER])
    return (target-DEFAULT[PER])/SCALE[PER]
def decode(g,obs):
    arr=obs.at(41+TO_ROBOT)*SCALE+DEFAULT
    return tuple(arr.at(np.arange(j,16,4)) for j in range(4))
def coefficients(g,params,uy,uz):
    rows=np.array([[params["bank"][id].get(k,0.) for k in COLS] for id in ORDER])
    assert np.isfinite(rows).all()
    assert (rows[:,COLS.index("expo")]>.05).all()
    ay=abs(uy);az=abs(uz)
    transverse=ay+az
    div=g.high(.014,transverse)
    weights=g.cat(1.-transverse/div,g.high(0.,uy)/div,g.high(0.,-uy)/div,g.high(0.,uz)/div,g.high(0.,-uz)/div)
    table=weights.mm(rows)
    a={k:table.at(i) for i,k in enumerate(COLS)}
    norm=(transverse/.05).clip(0.,1.55)
    gain=g.op("Pow",norm,a["expo"])
    for k in ("yc","ys","zc","zs"):a[k]=a[k]*gain
    bias=(norm/.75).clip(0.,1.)
    for k in ("vx0","yaw0"):a[k]=a[k]*bias
    return a,transverse
def advance_phase(g,knees,hips,phase,aim,ramp,b,ps):
    # The two normal modes are pitch differences of knee and total compensated hip angle.
    cp=-knees.dot(LR)*(.25/b)
    sp=(hips.dot(LR)*.25-.5*b*cp)/ps
    radius=g.op("Sqrt",cp*cp+sp*sp)
    tiny=radius<.03
    den=g.where(tiny,1.,radius);cp=g.where(tiny,1.,cp);sp=g.where(tiny,0.,sp)
    cap=(1.-ramp)*(1.-ramp)
    radial=g.where(radius<1.05,g.high(g.low(aim,radius+.075),radius-.11),.08)
    nr=g.low(1.,cap,radial)*g.where(aim>0.,1.,0.)
    C=g.op("Cos",phase);S=g.op("Sin",phase)
    return ((cp*C-sp*S)*nr)/den,((sp*C+cp*S)*nr)/den
def slow(g,obs,params,old,prev_k):
    hx,hy,knee,wheel=old
    ux,uy,uz=(obs.at(i) for i in (6,7,8))
    p,transverse=coefficients(g,params,uy,uz)
    kk=prev_k.clip(.13,.76)*.85+p["k"]*.15
    ramp=((kk-p["k"])/(.62-p["k"])).clip(0.,1.)
    hh=p["h"]+(.105-p["h"])*ramp
    aim=(transverse/.018).clip(0.,1.)
    b,ps=params["b"],params["ps"]
    c,s=advance_phase(g,knee,hy,p["f"]*(2.*math.pi/50.),aim,ramp,b,ps)
    c2=c*c-s*s;s2=2.*c*s
    c3=c2*c-s2*s;s3=s2*c+c2*s
    pitch=p["pc"]*c+p["pn"]*s
    roll=p["rc"]*c2+p["rs"]*s2
    twist=p["tc"]*c3+p["tn"]*s3
    err=4.*obs.at(2)-uz
    off=p["ell"]-p["gx"]*4.*obs.at(0)
    across=p["yc"]*c+p["ys"]*s+p["jc"]*c3+p["js"]*s3
    turn=p["zc"]*c+p["zs"]*s
    fore=p["L"]*c+p["ls"]*s-(p["gy"]*err).clip(-.035,.035)+twist
    h=(hh+turn)*LR+(off+roll)+across*DIAG+fore*FB
    y=(-.5*kk-.044*ramp)*FB+(.5*b*c+ps*s)*LR-.5*pitch
    k=kk*FB-(b*c)*LR+pitch
    common=.78*.25*wheel.dot([1.]*4)-.22*(ux+p["vx0"])/.081
    integral=0.
    if any(row.get("ki",0.)>0. for row in params["bank"].values()):
        # Velocity-form PI. Recover the preceding P term from the fore/aft hip targets.
        cp=-.25*knee.dot(LR)/b
        sp=(.25*hy.dot(LR)-.5*b*cp)/ps
        cp3=cp*cp*cp-3.*cp*sp*sp;sp3=3.*cp*cp*sp-sp*sp*sp
        before=(p["L"]*cp+p["ls"]*sp+p["tc"]*cp3+p["tn"]*sp3-.25*hx.dot(FB))/g.high(.01,p["gy"])
        past=.25*wheel.dot(LR)-(p["w"]*sp+p["wc"]*cp+p["fc"]*cp3+p["fs"]*sp3)
        last=.081/.18*past-(uz+p["yaw0"])+(p["gw"]*before).clip(-.8,.8)
        r2=cp*cp+sp*sp
        gate=(r2>.995**2)&(r2<1.005**2)&(p["gy"]>.01)&(p["ki"]>.0001)
        integral=g.where(gate,(.993*last-.02*p["ki"]*err).clip(-.28,.28),0.)
    diff=.18/.081*(uz+p["yaw0"]+integral-(p["gw"]*err).clip(-.8,.8))+p["w"]*s+p["wc"]*c+p["fc"]*c3+p["fs"]*s3
    w=common+diff*LR
    return encoded(g,h,y,k,w)
def park(g,old,pre,step=.022,rate=.23,shoulder=.11,crouch=.042):
    x,y,k,w=old
    goal=g.low(.611,pre+step)
    cx=x*(1.-rate)+rate*shoulder*np.array(LR)
    ck=goal*FB+(1.-rate)*(k-pre*FB)
    cy=(-.5*goal-rate*crouch)*FB+(1.-rate)*(y+.5*pre*FB)
    cw=w*(1.-1.8*rate)
    return encoded(g,cx,cy,ck,cw)
def coast(g,obs,old,pre,step,rate,shoulder,crouch,lift,fade,advance_rate,gain,gw,minalpha):
    # Unload diagonal pairs while the knee reference approaches the factory stance.
    x,y,k,w=old
    fallback=park(g,old,pre,step=step,rate=rate,shoulder=shoulder,crouch=crouch)
    cp=-k.dot(LR)*(.25/.08)
    sp=(y.dot(LR)*.25-.04*cp)/.01
    r=g.op("Sqrt",cp*cp+sp*sp)
    goal=g.low(.611,pre+step)
    limit=((.6-goal)/fade).clip(0.,1.)
    new=limit*g.high(g.low(1.,r),g.where(r>.16,minalpha,0.))
    c0=math.cos(advance_rate*2.*math.pi/50.)
    s0=math.sin(advance_rate*2.*math.pi/50.)
    den=g.high(.00001,r)
    c=(c0*cp-s0*sp)*new/den;s=(s0*cp+c0*sp)*new/den
    wz=obs.at(2)*4.
    a=(x-.25*x.dot(FB)*FB)*(1.-rate)+shoulder*rate*np.array(LR)+(lift*c-gain*wz)*FB
    b=(-.5*goal-crouch)*FB+(.04*c+.01*s)*LR
    d=goal*FB-.08*c*LR
    e=.55*.25*w.dot([1.]*4)+(-1.4*s-.6*c-(gw*wz*.18/.081).clip(-1.,1.))*LR
    return g.where((r<.03)|(r>1.1),fallback,encoded(g,a,b,d,e))
def build(params,base=BASE):
    if sha(base)!=REF_HASH:raise ValueError("unrecognised source policy")
    model=onnx.load(str(base))
    assert len(model.graph.node)==7 and model.graph.node[-1].output[0]=="actions"
    assert model.opset_import[0].version==18 and model.ir_version==10
    model.graph.node[-1].output[0]="stock_actions"
    g=Graph(model);obs=T(g,"obs");stock=T(g,"stock_actions")
    old=decode(g,obs)
    h,y,k,w=old;pre=.25*k.dot(FB)
    err=abs(k.dot(DIAG))+abs((y+.5*k).dot([1.]*4))+abs(w.at(0)-w.at(2))+abs(w.at(1)-w.at(3))
    was=(pre>.11)&(pre<.595)&(err<.00005)
    speed=g.high(abs(obs.at(6)),abs(obs.at(7)),abs(obs.at(8)))
    upright=(obs.at(5)<-.94)&(g.high(abs(obs.at(0)),abs(obs.at(1)),abs(obs.at(2)))<.58)
    begin=(speed>.006)&(speed<.085)
    keep=was&(speed>.004)&(speed<.098)
    low=slow(g,obs,params,old,pre)
    finish=park(g,old,pre,**params["park"])
    if params.get("coast"):
        radial=-.25*k.dot(LR)/params["b"]
        circle=(.25*y.dot(LR)-.04*radial)/params["ps"]
        transverse=(radial*radial+circle*circle)>.0009
        finish=g.where(transverse,coast(g,obs,old,pre,**params["coast"]),finish)
    post=g.where((speed<.0061)&was&upright,finish,stock)
    g.op("Where",(begin|keep)&upright,low,post,output="actions")
    model.graph.name="s10_phase_control_simulation_only"
    model.doc_string="Offline simulation research. Unmodified native 57 -> 16 MLP plus low-speed oscillator and brief stop transition. No hardware verification."
    model.producer_name="wheel_lab";model.producer_version="1.0"
    onnx.checker.check_model(model,full_check=True)
    return model
def serialize(params,base=BASE):
    return build(params,base).SerializeToString(deterministic=True)
if __name__=="__main__":
    import sys
    from pathlib import Path
    if len(sys.argv)!=3:raise SystemExit("python compose.py path/to/parameters.json path/to/new-file.onnx")
    params=json.loads(Path(sys.argv[1]).read_bytes())
    payload=serialize(params)
    f=Path(sys.argv[2])
    if f.exists() and f.read_bytes()!=payload:raise FileExistsError(f)
    if not f.exists():f.write_bytes(payload)
    print(f.name,len(payload),sha(f))
