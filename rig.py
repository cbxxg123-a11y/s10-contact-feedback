"""Offline S10 physics fixture. Simulated signals only. No ROS, DDS, hardware or network interface."""
from __future__ import annotations
import os,sys,math,json,copy,hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Callable
P=Path(__file__).resolve().parent
if (P/"store/py").is_dir():sys.path.insert(0,str(P/"store/py"))
import numpy as np
import mujoco as mj
import onnxruntime as ort
SDK=P/"store/sdk/src/S10_sdk_deploy"
FLAT=SDK/"S10_description/s10_mjcf/mjcf/S10.xml"
BASE=SDK/"policy/policy.onnx"
PER=np.array([0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15])
TO_ROBOT=np.argsort(PER)
DT=.001
STRIDE=20
HZ=50
DEFAULT=np.array([.05,-.35,.65,0,-.05,-.35,.65,0,.05,.35,-.65,0,-.05,.35,-.65,0])
SCALE=np.tile([.125,.25,.25,5.],4)
START=np.array([-.438,-1.16,2.76,0,.438,-1.16,2.76,0,-.438,1.16,-2.76,0,.438,1.16,-2.76,0])
STAND_KP=np.tile([120.,120.,120.,0.],4)
KP=np.tile([80.,80.,80.,0.],4)
KD=np.tile([2.,2.,2.,.8],4)
CMD=np.array([1.5,.5,.6])
LABELS=tuple(f"{x}_{j}_joint" for x in ("fl","fr","hl","hr") for j in ("hipx","hipy","knee","wheel"))
def sha(f):
    with Path(f).open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def frozen_json(path,data):
    path=Path(path)
    b=(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()==b:return
        raise ValueError("file differs, preserve original "+path.name)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as out:out.write(b)
def check_sources():
    ref=json.loads((P/"store/integrity.json").read_bytes())
    for f,h in ref.items():
        if f.startswith("sdk/"):
            assert (P/"store"/f).resolve().is_relative_to((P/"store/sdk").resolve())
            assert sha(P/"store"/f)==h,f
def net(path=BASE):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.add_session_config_entry("session.inter_op.allow_spinning","0")
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session=ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])
    assert [n.name for n in session.get_inputs()]==["obs"]
    assert [n.name for n in session.get_outputs()]==["actions"]
    assert session.get_inputs()[0].shape[-1]==57 and session.get_outputs()[0].shape[-1]==16
    def apply(obs):
        return session.run(["actions"],{"obs":obs.reshape(1,57)})[0][0]
    return apply
@dataclass(frozen=True)
class Condition:
    friction:float=1.
    mass:float=0.
    delay:int=0
    condim:int=3
    slope:float=0.
    initial_yaw:float=0.
    terrain:str="flat"
    torque_scale:float=1.
    gravity_scale:float=1.
    damping:float=0.
    roll_friction:float=.001
    noise:float=0.
    seed:int=1207
    warmup:float=4.
    sensor:bool=False
def posture(h):
    hip=-math.acos(h/.36)
    knee=min(2.7227,-2*hip)
    return np.array([0,hip,knee,0,0,hip,knee,0,0,-hip,-knee,0,0,-hip,-knee,0])
def euler(d):
    w,x,y,z=d.qpos[3:7]
    return np.array([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),math.asin(min(1,max(-1,2*(w*y-z*x)))),
           math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))])
def curve(t):
    u=min(1.,max(0.,t*.5));return u*u*(3-2*u),3*u*(1-u)
def stand_law(t):
    if t<=2:
        a,da=curve(t);diff=posture(.08)-START
        pos=START+diff*a;vel=diff*da
    else:
        a=curve(t-2)[0];b=curve(t-2+.005)[0]
        pos=posture(.08+.2*a);vel=(posture(.08+.2*b)-pos)/.005
    return STAND_KP,np.tile([2.,2.,2.,float(t>2)],4),pos,vel
def act_law(action,i):
    ratio=min(1.,i/150)
    kp=KP if i>=150 else KP*(.2+.8*ratio)
    kd=KD if i>=150 else KD*1.5
    shifts=action[TO_ROBOT]*ratio*SCALE
    pos=DEFAULT+shifts;pos[3::4]=0.
    vel=np.zeros(16);vel[3::4]=shifts[3::4]
    return kp,kd,pos,vel
def body_frame(d):
    q=d.qpos[3:7];mat=np.empty(9)
    mj.mju_quat2Mat(mat,q)
    return mat.reshape(3,3)
def observation(d,cmd,previous,sensor=False):
    s=np.empty(57,dtype=np.float32)
    s[:3]=.25*d.qvel[3:6]
    s[3:6]=-body_frame(d)[2,:]
    if sensor:
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,d.sensordata[:4])
        s[:3]=.25*d.sensordata[7:10]
        s[3:6]=-rot[6:]
    s[6:9]=cmd
    s[9:25]=(d.qpos[7:23]-DEFAULT)[PER]
    s[21:25]=0
    s[25:41]=.05*d.qvel[6:22][PER]
    s[41:57]=previous
    return s
def plant(condition,source=None):
    c=condition
    if source is None:
        if c.terrain!="flat":
            from obstacles import terrain_model
            model=terrain_model(c.terrain)
        else:model=mj.MjModel.from_xml_path(str(FLAT))
    else:model=copy.copy(source)
    model.opt.timestep=DT
    # The official track has an additional free joint after the robot.
    assert model.nu==16 and model.nq>=23 and model.nv>=22
    assert np.array_equal(model.jnt_qposadr[1:17],np.arange(7,23))
    assert np.array_equal(model.jnt_dofadr[1:17],np.arange(6,22))
    assert tuple(model.actuator(i).name for i in range(model.nu))==LABELS
    assert tuple(model.joint(i+1).name for i in range(model.nu))==LABELS
    assert np.array_equal(model.actuator_trnid[:,0],np.arange(1,17))
    assert np.allclose(model.actuator_gear[:,0],1.)
    assert model.opt.integrator==mj.mjtIntegrator.mjINT_EULER
    if c.mass:
        model.body("base_link").mass[0]+=c.mass
        mj.mj_setConst(model,mj.MjData(model))
    if c.gravity_scale!=1:model.opt.gravity[2]*=c.gravity_scale
    if c.torque_scale!=1:
        model.actuator_ctrlrange[:]*=c.torque_scale
        model.jnt_actfrcrange[1:]*=c.torque_scale
    if c.damping:model.dof_damping[6+3:22:4]+=c.damping
    for i in range(model.ngeom):
        geom=model.geom(i)
        if int(geom.contype[0])==0:continue
        if c.friction!=1:geom.friction[0]=c.friction
        if c.condim!=3:
            geom.condim[0]=c.condim
            if c.condim==6:geom.friction[2]=c.roll_friction
    if c.slope:
        model.geom("floor").quat[:]=[math.cos(c.slope*.5),0.,-math.sin(c.slope*.5),0.]
        mj.mj_setConst(model,mj.MjData(model))
    return model
def advance(model,d,params,count,loads=None,orders=None,offset=0):
    kp,kd,pos,vel=params
    q=d.qpos[7:23];dq=d.qvel[6:22]; ctrl=d.ctrl; applied=d.qfrc_actuator[6:22]
    for i in range(count):
        ctrl[:]=kp*(pos-q)+kd*(vel-dq)
        if orders is not None:orders[offset+i]=ctrl
        mj.mj_step(model,d)
        if loads is not None:loads[offset+i]=applied
def packstate(d):
    return np.r_[d.qpos[:3],euler(d),d.qvel[:6]]
class Rig:
    """One pre-command start state copied before each paired trial."""
    def __init__(self,c=Condition(),base=None,source=None):
        self.c=c
        self.model=plant(c,source)
        self.base=net() if base is None else base
        d=mj.MjData(self.model)
        d.qpos[:3]=[0.,-2.5,.2]
        d.qpos[3:7]=[math.cos(c.initial_yaw*.5),0.,0.,math.sin(c.initial_yaw*.5)]
        d.qpos[7:23]=START
        mj.mj_forward(self.model,d)
        for i in range(800):advance(self.model,d,stand_law(i*.005),5)
        self.upright=packstate(d)
        previous=np.zeros(16,np.float32)
        zero=np.zeros(3)
        steps=round(c.warmup*HZ)
        assert steps>=150 and 0<=c.delay<20
        params=stand_law(4.)
        for i in range(steps):
            raw=self.base(observation(d,zero,previous,c.sensor))
            if c.delay:advance(self.model,d,params,c.delay)
            params=act_law(raw,i)
            advance(self.model,d,params,STRIDE-c.delay)
            previous=raw.copy()
        self.origin=d;self.previous=previous;self.params=params
        assert d.qpos[2]>.20 and max(abs(euler(d)[:2]))<.5,"standing check failed"
        self.start=packstate(d)
    def run(self,law,cmd,*,log=True,detail=False,preflight=True,impulse=None):
        cmd=np.asarray(cmd,dtype=float)
        assert cmd.ndim==2 and cmd.shape[1]==3 and np.isfinite(cmd).all()
        count=len(cmd);d=copy.copy(self.origin);prev=self.previous.copy()
        states=np.empty((count+1,12));states[0]=packstate(d)
        loads=np.empty((count*STRIDE,16)) if log else None
        orders=np.empty_like(loads) if detail and log else None
        observations=np.empty((count,57),dtype=np.float32) if detail else None
        outputs=np.empty((count,16),dtype=np.float32) if detail else None
        delay=self.c.delay;params=self.params
        rand=np.random.default_rng(self.c.seed)
        if preflight:
            trial=law(observation(d,np.zeros(3),prev))
            expected=self.base(observation(d,np.zeros(3),prev))
            if not np.allclose(trial,expected,rtol=1e-6,atol=1e-6):
                raise ValueError("branch at zero speed differs from base")
        for j,u in enumerate(cmd):
            if impulse and j in impulse:d.qvel[:3]+=impulse[j]
            s=observation(d,u,prev,self.c.sensor)
            if self.c.noise:
                s[:6]+=rand.normal(0,self.c.noise,6)
                s[9:21]+=rand.normal(0,self.c.noise,12)
                s[25:41]+=rand.normal(0,self.c.noise,16)
            raw=law(s)
            if raw.shape!=(16,) or not np.all(np.isfinite(raw)):raise ValueError("invalid policy output")
            if detail:observations[j]=s;outputs[j]=raw
            if delay:advance(self.model,d,params,delay,loads,orders,j*STRIDE)
            params=act_law(raw,200+j)
            advance(self.model,d,params,STRIDE-delay,loads,orders,j*STRIDE+delay)
            prev=raw
            states[j+1]=packstate(d)
        states[:,5]=np.unwrap(states[:,5])
        if not np.isfinite(states).all() or np.any(d.warning.number):raise ValueError("physics warning")
        return dict(s=states,loads=loads,orders=orders,obs=observations,outputs=outputs,cmd=cmd)

def constant(u,T=10.,stop=2.):
    frames=np.zeros((round((T+stop)*HZ),3))
    frames[:round(T*HZ)]=u
    return frames
def rel(states):
    x,y,angle=states[0,[0,1,5]]
    c=math.cos(angle);s=math.sin(angle)
    return (states[:,[0,1,5]]-[x,y,angle])@np.array([[c,-s,0],[s,c,0],[0,0,1]])
def heat(loads):
    sq=np.mean(loads**2,axis=0)
    return dict(tau2=float(sq.sum()),peak_joint=float(sq.max()),max_id=LABELS[int(sq.argmax())],
              peak_torque=float(np.max(abs(loads))),wheel_tau2=float(sq[3::4].sum()),
              ripple=float(np.sqrt(np.mean(np.diff(loads,axis=0)**2))))
def summarize(trial,T=10,axis=0,target=.05):
    frames=round(T*HZ)
    s=trial["s"];a=s[:frames+1];pos=rel(a)
    d=pos[-1];v=d/T
    late=(d-pos[frames//2])/((frames-frames//2)/HZ)
    yearly=np.diff(pos[::HZ,axis],axis=0)
    good=int(np.sum(np.sign(target)*yearly>0)) if target else 0
    other=np.linalg.norm(np.delete(d,axis)[:1]) if axis<2 else np.linalg.norm(d[:2])
    other_yaw=abs(d[2]) if axis!=2 else 0.
    stop=s[-1]-s[-1-HZ] if len(s)>=frames+1+HZ else np.zeros(12)
    stop_xy=float(np.linalg.norm(stop[:2]))
    stop_yaw=abs(float(stop[5]))
    tilt=float(np.max(np.linalg.norm(s[:,3:5],axis=1)))
    fall=bool(tilt>1. or s[:,2].min()<.19)
    passed=bool(target and .75<=v[axis]/target<=1.25 and .75<=late[axis]/target<=1.25 and good>=.8*T
                and other<=.10 and other_yaw<=.10 and stop_xy<=.03 and stop_yaw<=.03 and not fall and len(s)>=frames+1+2*HZ)
    out=dict(x=float(d[0]),y=float(d[1]),yaw=float(d[2]),v=float(v[axis]),v_late=float(late[axis]),positive_s=good,
          stop_xy=stop_xy,stop_yaw=stop_yaw,cross_xy=float(other),cross_yaw=float(other_yaw),
          peak_tilt=tilt,rms_tilt=float(np.sqrt(np.mean(np.sum(a[:,3:5]**2,axis=1)))),
          min_height=float(s[:,2].min()),height_sd=float(a[:,2].std()),
          omega_rms=float(np.sqrt(np.mean(np.sum(a[:,9:12]**2,axis=1)))),
          fall=fall,passed=passed)
    if trial["loads"] is not None:out.update(heat(trial["loads"][:frames*STRIDE]))
    return out
if __name__=="__main__":
    import time
    check_sources()
    started=time.time()
    robot=Rig()
    print("stand",np.round(robot.upright[:6],4),"ready",np.round(robot.start[:6],4),flush=True)
    rows=[]
    for name,scale in (("intent",np.ones(3)),("dds",CMD)):
        for axis in range(3):
            u=np.eye(3)[axis]*.05*scale
            v=robot.run(robot.base,constant(u),detail=True)
            info=summarize(v,axis=axis,target=u[axis])
            rows.append(dict(regime=name,axis=axis,input=float(u[axis]),**info))
            print(name,axis,{k:round(info[k],5) for k in ("x","y","yaw","v","v_late","tau2","peak_joint","omega_rms","stop_xy","stop_yaw")},"passed",info["passed"],flush=True)
    frozen_json(P/"reports/base.json",dict(protocol_sha256=sha(P/"protocol.md"),model=sha(BASE),mj=mj.__version__,ort=ort.__version__,rows=rows))
    print("seconds",round(time.time()-started,2))
