"""Out-of-protocol simulation sensitivity check, after sealing V2. No device or middleware."""
import suite as bench
from rig import *
F=np.float32
DIR=np.array([1,1,-1,1, 1,-1,1,-1, -1,1,-1,1, -1,-1,1,-1],dtype=F)
DEG=np.array([-35,-145,156,0, 35,-145,156,0, -35,145,-156,0, 35,145,-156,0],dtype=F)
OFF=DEG.astype(float)/180.*np.pi
ROFF=(DEG/F(180)).astype(float)*np.pi
ROFF=ROFF.astype(F)
def message_like(d,cmd,prev):
    # Emulate float transfer and rpy gravity reconstruction. No ROS serialization.
    s=np.empty(57,F)
    w,x,y,z=d.sensordata[:4]
    a=F(math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    b=F(math.asin(np.clip(2*(w*y-x*z),-1,1)))
    s[:3]=d.sensordata[7:10].astype(F)*F(.25)
    s[3:6]=np.sin(b),-np.cos(b)*np.sin(a),-np.cos(a)*np.cos(b)
    s[6:9]=(cmd/CMD).astype(F)*CMD.astype(F)
    q=((d.qpos[7:23]-OFF)*DIR).astype(F)
    dq=(d.qvel[6:22]*DIR).astype(F)
    s[9:25]=((q*DIR+OFF).astype(F)-DEFAULT.astype(F))[PER]
    s[21:25]=0
    s[25:41]=(dq*DIR)[PER]*F(.05)
    s[41:]=prev
    return s
def transform(p):
    kp,kd,q,dq=(v.astype(F) for v in p)
    kp[3::4]=0
    return kp,kd,(q-ROFF)*DIR*DIR+OFF,dq*DIR*DIR
def command_law(raw,i):
    ratio=F(min(1.,i/150))
    kp=KP.astype(F)*F(.2+.8*float(ratio))
    kd=KD.astype(F)*F(1.5 if i<150 else 1.)
    delta=(raw*ratio)[TO_ROBOT]*SCALE.astype(F)
    q=DEFAULT.astype(F)+delta
    q[3::4]=0
    dq=np.zeros(16,F)
    dq[3::4]=delta[3::4]
    return transform((kp,kd,q,dq))
def build_initial(m):
    data=mj.MjData(m)
    data.qpos[:3]=[0,-2.5,.2]
    data.qpos[3:7]=[1,0,0,0]
    data.qpos[7:]=START.astype(F)
    mj.mj_forward(m,data)
    for i in range(800):advance(m,data,transform(stand_law(i*.005)),5)
    assert data.qpos[2]>.19
    return data
def play(m,data,prev,fn,cmds,offset):
    d=copy.copy(data)
    outputs=[];states=[packstate(d)]
    loads=np.empty((len(cmds)*20,16),float)
    delta=0.
    for j,u in enumerate(cmds):
        s=message_like(d,u,prev)
        delta=max(delta,float(np.max(np.abs(s-observation(d,u,prev,sensor=True)))))
        prev=fn(s)
        assert np.isfinite(prev).all()
        advance(m,d,command_law(prev,j+offset),20,loads,offset=j*20)
        outputs.append(prev);states.append(packstate(d))
    states=np.array(states);states[:,5]=np.unwrap(states[:,5])
    assert np.isfinite(states).all() and not np.any(d.warning.number)
    return dict(s=states,outputs=np.asarray(outputs),loads=loads,worst_single_obs_delta=delta)
def main():
    bench.priority();check_sources()
    regs=bench.laws("v2")
    m=plant(Condition());init=build_initial(m)
    rows=[];by_time=[]
    prev=np.zeros(16,F);idle=np.zeros(3)
    for frame in range(201):
        s=message_like(init,idle,prev)
        if frame in (0,75,150,200):
            items=[]
            for scope,axis,u in bench.basic_cases(False):
                pair=[]
                for name,fn in regs.items():
                    t=play(m,init,prev,fn,constant(np.eye(3)[axis]*u),frame)
                    r=bench.battery(t,10,axis,u)
                    r.update(axis=bench.AXES[axis],model=name,scope=scope,target=float(u),onset_s=frame/HZ,
                             observation_roundoff=t["worst_single_obs_delta"])
                    pair.append(r);rows.append(r)
                    if name=="candidate":items.append(r)
                assert pair[0]["start_sha"]==pair[1]["start_sha"]
            passed=sum(r['passed'] for r in items)
            correct=sum(r['sustained'] for r in items)
            fallen=sum(r['fall'] for r in items)
            by_time.append(dict(onset=frame/HZ,pass_count=passed,direction=correct,falls=fallen))
            print("onset",frame/HZ,"passes",passed,"direction",correct,"falls",fallen,
                  [(r["scope"],r["axis"],round(r["v"],5),round(r["v_late"],5)) for r in items],flush=True)
        if frame==200:break
        prev=regs["native"](s)
        assert np.array_equal(prev,regs["candidate"](s)),"idle path unexpectedly changed"
        advance(m,init,command_law(prev,frame),20)
    assert len(rows)==48
    bench.write_table(P/"evidence/entry.csv",rows)
    frozen_json(P/"evidence/entry.json",dict(version="v2",code=sha(Path(__file__)),idle_equal=200,
        max_roundoff=max(r['observation_roundoff'] for r in rows),by_time=by_time))
if __name__=="__main__":main()
