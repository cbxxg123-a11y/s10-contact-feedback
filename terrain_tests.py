"""Pre-declared physical obstacles and continuing command tests for a frozen graph."""
from suite import *
TERRAIN=["flat","ledge_25","ledge_65","ledge_95","bar_50","ramp_5","ramp_10","stairs_45","near_15","near_35"]
def dynamic_score(z,cmd,sections):
    s=z["s"]
    out=dict(**heat(z['loads']),pos_digest=state_hash(s),action_digest=state_hash(z["outputs"]),
        fall=bool(max(np.linalg.norm(s[:,3:5],axis=1))>1. or min(s[:,2])<.19),
        max_tilt=float(np.linalg.norm(s[:,3:5],axis=1).max()),
        max_abs_roll=float(abs(s[:,3]).max()),max_abs_pitch=float(abs(s[:,4]).max()),
        peak_angular_speed=float(np.linalg.norm(s[:,9:12],axis=1).max()),
        full_x=float(s[-1,0]),top_z=float(s[:,2].max()),
        stop_xy=float(np.linalg.norm(s[-1,:2]-s[-51,:2])),stop_w=float(abs(s[-1,5]-s[-51,5])))
    idx=0;segments=[]
    for span,vector in sections:
        u=np.array(vector,dtype=float)
        mid=idx+round(span*HZ)
        x=s[idx:mid+1];tr=rel(x)
        # Net displacement projected at the start, and integration of tangents in the instantaneous heading.
        dxy=np.diff(x[:,:2],axis=0);heads=.5*(x[1:,5]+x[:-1,5])
        a=np.cos(heads);b=np.sin(heads)
        local=np.array([a@dxy[:,0]+b@dxy[:,1],a@dxy[:,1]-b@dxy[:,0],tr[-1,2]])/span
        seg=dict(duration=span,vx=float(u[0]),vy=float(u[1]),wz=float(u[2]),net_dx=float(tr[-1,0]),net_dy=float(tr[-1,1]),net_yaw=float(tr[-1,2]),actual_x=float(local[0]),actual_y=float(local[1]),actual_w=float(local[2]),
          signed_ok=bool(np.all((u==0)|(u*local>0))),
          within_tolerance=bool(np.all((u==0)|(abs(local-u)<=.25*abs(u)))),
          last_height=float(x[-1,2]),end_x=float(x[-1,0]))
        segments.append(seg);idx=mid
    assert idx==len(cmd)
    return out,segments
def command(seq):
    return np.vstack([np.tile(u,(round(t*HZ),1)) for t,u in seq])
def jobs(name):
    if name=="dynamic":
        for a,vec in enumerate(np.eye(3)*.05):
            yield "reverse_"+AXES[a],[(5,vec),(5,-vec),(5,vec),(2,[0,0,0])]
            yield "sustain_"+AXES[a],[(60,vec),(2,[0,0,0])]
        for k,u in enumerate([[.03,.03,.03],[.05,-.025,-.03],[-.04,.025,-.04],[.03,-.04,.04]]):
            yield "compound_"+str(k+1),[(10,u),(2,[0,0,0])]
    elif name.startswith("near_"):
        yield "slow",[(20,[.05,0,0]),(2,[0,0,0])]
    else:
        fast=[(6,[.65,0,0]),(2,[0,0,0])]
        yield "direct",fast
        yield "approach",[(3,[.05,0,0])]+fast
def test_terrain(d,nn,name):
    started=time.time()
    out=d/"extra"/(name+".json")
    data=dict(source=sha(Path(__file__)),candidate=sha(d/"candidate.onnx"),rows=[],parts=[])
    if out.exists():
        ready=json.loads(out.read_bytes())
        assert ready["source"]==data["source"] and ready["candidate"]==data["candidate"]
        return ready
    config=Condition(terrain="flat" if name=="dynamic" else name)
    try:r=Rig(config,nn["native"])
    except (ValueError,AssertionError) as exc:r=None;data["startup_error"]=str(exc)
    for case,seq in jobs(name):
        cmd=command(seq)
        for key,fn in nn.items():
            caseid=dict(scene=name,task=case,model=key)
            try:
                if r is None:raise ValueError("did not stand")
                z=r.run(fn,cmd,detail=True)
                metrics,parts=dynamic_score(z,cmd,seq)
                summary=dict(**caseid,**metrics,status="ok")
                if name!="dynamic":
                    cutoff=2.18 if name.startswith("stairs") else 2.5 if name.startswith("ramp") else .78 if name.startswith("near") else 1.12
                    summary.update(cutoff=cutoff,active_x=parts[-2]["end_x"],cleared=bool(parts[-2]["end_x"]>cutoff and not summary["fall"]))
                data["parts"].extend([dict(**caseid,step=j,**s) for j,s in enumerate(parts)])
                if name!="dynamic" or case.startswith("reverse"):
                    trajectory(z["s"],d/"traces"/"extra"/f"{name}_{case}_{key}.csv")
            except (ValueError,AssertionError) as exc:
                summary=dict(**caseid,status="failed",error=str(exc))
            data["rows"].append(summary)
    frozen_json(out,data)
    print(name,round(time.time()-started,2),[(q["model"][0],round(q.get("active_x",0),2),q.get("fall","error")) for q in data["rows"] if name!="dynamic" or q["model"]=="candidate"],flush=True)
    return data
if __name__=="__main__":
    priority();check_sources()
    v=sys.argv[1];nn=laws(v);d=verify(v)
    for case in (sys.argv[2:] or TERRAIN+["dynamic"]):test_terrain(d,nn,case)
