"""Paired simulation tests. No robot, transport library, or GUI."""
from __future__ import annotations
from rig import *
from dataclasses import asdict
import csv,time,sys
import compose
from obstacles import verify_track
from select_flat import priority
DEFAULT_CASES={
   "reference":Condition(),
   "rubber64":Condition(friction=.64),"rubber132":Condition(friction=1.32),
   "plus2":Condition(mass=2.),"plus4":Condition(mass=4.),
   "late4":Condition(delay=4),"late10":Condition(delay=10),"late15":Condition(delay=15),
   "sampled":Condition(sensor=True),"rolling":Condition(condim=6),"wheel":Condition(damping=.022),
   "rotated":Condition(initial_yaw=math.pi/2),"settled":Condition(warmup=6.74),
   "noisy":Condition(noise=.002,seed=1207),
   "together":Condition(mass=1.5,friction=.8,delay=5,damping=.01,sensor=True),
   "course":Condition(terrain="track")}
AXES="xyw"
def verify(version):
    d=P/"sealed"/version
    card=json.loads((d/"sealed.json").read_bytes())
    assert sha(BASE)==card['source_sha256']
    assert sha(d/"candidate.onnx")==card['candidate_sha256']
    assert sha(d/"parameters.json")==card['parameters_sha256']
    for f,h in card["files"].items():
        if f in ("rig.py","obstacles.py","holdout_v1.md","protocol.md"):assert sha(P/f)==h,f
    return d
def laws(version):
    d=verify(version)
    return {"native":net(),"candidate":net(d/"candidate.onnx")}
def write_bytes(f,b):
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():assert f.read_bytes()==b
    else:
        with f.open("xb") as dst:dst.write(b)
def write_table(f,rows):
    import io
    names=list(dict.fromkeys(k for r in rows for k in r))
    data=io.StringIO(newline="")
    w=csv.DictWriter(data,names,lineterminator="\n")
    w.writeheader();w.writerows(rows)
    write_bytes(f,data.getvalue().encode("utf-8-sig"))
def state_hash(s):
    return hashlib.sha256(np.ascontiguousarray(s,dtype="<f8").tobytes()).hexdigest()
def trajectory(s,f):
    tr=rel(s)
    cols=np.column_stack((np.arange(len(s))/50,tr,s[:,2:5],s[:,6:12]))
    import io
    a=io.StringIO()
    np.savetxt(a,cols,fmt="%.10g",delimiter=",",comments="",header="time_s,dx_body_m,dy_body_m,dyaw_rad,z,roll,pitch,world_vx,world_vy,world_vz,body_wx,body_wy,body_wz")
    write_bytes(f,a.getvalue().encode("ascii"))
def battery(t,T,axis,target):
    m=summarize(t,T,axis,target)
    stop=t["loads"][round(T*1000):]
    for area,z in [("full",t["loads"]),("park",stop)]:
        for k,v in heat(z).items():m[area+"_"+k]=v
    s=t["s"];N=round(T*HZ)
    tr=rel(s)
    m.update(state_sha=state_hash(s),start_sha=state_hash(s[0]),load_sha=state_hash(t["loads"]),
           action_sha=state_hash(t["outputs"]),max_speed_xy=float(np.linalg.norm(s[:,6:8],axis=1).max()),
           exit_excursion_m=float(np.linalg.norm(s[N:,:2]-s[N,:2],axis=1).max()),
           exit_turn_rad=float(abs(s[N:,5]-s[N,5]).max()),
           exit_omega_max=float(np.linalg.norm(s[N:,9:12],axis=1).max()),
           clear_sign=bool(not m["fall"] and m["v"]*target>0),
           sustained=bool(not m["fall"] and m["v"]*target>0 and m["v_late"]*target>0 and m["positive_s"]>=T*.8))
    idx=slice(N//2,N+1)
    z=tr[idx]
    A=np.column_stack([np.arange(len(z))*.02,np.ones(len(z))])
    beta=np.linalg.lstsq(A,z,rcond=None)[0]
    detrended=z-A@beta
    m.update(fit_v=float(beta[0,axis]),lat_sd_mm=float(np.linalg.norm(detrended[:,:2].std(0))*1000),
        yaw_ptp_deg=float(np.ptp(detrended[:,2])*180/np.pi),tilt_sd_deg=float(np.linalg.norm(s[idx,3:5].std(0))*180/np.pi),
        motion_peak_omega=float(np.linalg.norm(s[:N+1,9:12],axis=1).max()),
        vertical_speed_sd=float(s[idx,8].std()),
        act_max=float(np.max(np.abs(t["outputs"]))),
        act_delta_max=float(np.max(np.abs(np.diff(t["outputs"],axis=0)))))
    return m
def basic_cases(include_devel):
    for sg in ([1,-1] if include_devel else [1]):
        for scope,scale in [("intent",np.ones(3)),("dds",CMD)]:
            for axis in range(3):yield scope,axis,sg*.05*scale[axis]
    if include_devel:yield "idle",0,0.
def simulate_case(d,name,c,nn,source=None,cases=None):
    start=time.time()
    f=d/"results"/(name+".json")
    if f.exists():
        got=json.loads(f.read_bytes())
        assert got["settings"]==asdict(c) and got["candidate"]==sha(d/"candidate.onnx")
        assert got["runner"]==sha(Path(__file__)),f
        return got["rows"]
    out=dict(rows=[],joint=[],name=name,settings=asdict(c),runner=sha(Path(__file__)),candidate=sha(d/"candidate.onnx"))
    cases=list(basic_cases(name=="reference") if cases is None else cases)
    try:
        if c.terrain=="track":verify_track()
        r=Rig(c,base=nn["native"],source=source)
    except (AssertionError,ValueError) as problem:
        out["startup_error"]=str(problem)
        r=None
    for scope,axis,u in cases:
        for key,fn in nn.items():
            row=dict(condition=name,scope=scope,axis=AXES[axis],target=float(u),model=key)
            try:
                if r is None:raise ValueError("did not stand")
                cmd=constant(np.eye(3)[axis]*u)
                trial=r.run(fn,cmd,detail=True)
                summary=battery(trial,10,axis,u)
                if name in ("reference","course"):
                    keyname=f"{scope}_{AXES[axis]}_{'p' if u>=0 else 'n'}_{key}.csv"
                    trajectory(trial["s"],d/"traces"/name/keyname)
                for phase,seg in [("active",trial["loads"][:10000]),("stop",trial["loads"][10000:]),("full",trial["loads"])]:
                    out["joint"].append(dict(**row,phase=phase,**{k:float(v) for k,v in zip(LABELS,np.mean(seg**2,0))}))
                row.update(summary,status="ok")
            except (ValueError,AssertionError) as exc:
                row.update(status="failed",error=str(exc),passed=False,clear_sign=False,sustained=False)
            out["rows"].append(row)
    frozen_json(f,out)
    final=[x for x in out["rows"] if x["model"]=="candidate" and x["target"]]
    print(name,round(time.time()-start,1),"ok",sum(q["status"]=="ok" for q in final),"direction",sum(q["sustained"] for q in final),"strict",sum(q["passed"] for q in final),"/",len(final),flush=True)
    return out["rows"]
def main(version,names,cases=DEFAULT_CASES):
    priority()
    check_sources()
    d=verify(version);nn=laws(version)
    source=plant(Condition())
    for name in names:
        c=cases[name]
        simulate_case(d,name,c,nn,source if c.terrain=="flat" else None)
if __name__=="__main__":
    main(sys.argv[1],sys.argv[2:] or list(DEFAULT_CASES))
