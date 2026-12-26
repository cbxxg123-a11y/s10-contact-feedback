"""Standard-library cross-check on the printed tables alone, independent of the simulator."""
from pathlib import Path
from collections import Counter, defaultdict
import csv,json,math,argparse,hashlib
P=Path(__file__).resolve().parent
def rows(root,key):
    with (root/(key+'.csv')).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(b):return hashlib.sha256(b).hexdigest()
def close(x,y):assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10),(x,y)
def flag(r,x):
    assert r[x] in ("True","False")
    return r[x]=="True"
def calculate(r):
    idx="xyw".index(r['axis'])
    dx,dy,heading=map(float,[r['x'],r['y'],r['yaw']])
    v=[dx,dy,heading][idx]/10
    close(v,float(r["v"]))
    offset=[abs(dy),abs(dx),math.hypot(dx,dy)][idx]
    turn=abs(heading) if idx!=2 else 0
    close(offset,float(r['cross_xy']));close(turn,float(r['cross_yaw']))
    fallen=float(r['peak_tilt'])>1 or float(r['min_height'])<.19
    assert fallen==flag(r,"fall")
    correct=int(r["positive_s"])>=8
    ratio=v/float(r["target"]);late=float(r["v_late"])/float(r["target"])
    strict=(.75<=ratio<=1.25 and .75<=late<=1.25 and correct and offset<=.1 and turn<=.1
            and float(r["stop_xy"])<=.03 and float(r["stop_yaw"])<=.03 and not fallen)
    assert strict==flag(r,"passed")
    sustained=ratio>0 and late>0 and correct and not fallen
    assert sustained==flag(r,"sustained")
    return strict,sustained
def key(r):return r['condition'],r['scope'],r['axis'],r['model']
def audit(root):
    setup=rows(root,"new_setup");conditions=set(r["condition"] for r in setup)
    assert len(conditions)==len(setup)==22
    actual={i for i in conditions if i.startswith("v2_s")}
    assert actual=={f"v2_s0{i}_compiled" for i in range(1,5)}
    summary=json.loads((root/"new_summary.json").read_bytes())
    full=rows(root,"new_cases");pairs=defaultdict(dict)
    assert len(full)==396
    bykey={key(r):r for r in full}
    assert len(bykey)==len(full)
    tally=defaultdict(Counter);failed=[]
    for r in full:
        c,s,axis,model=key(r)
        assert c in conditions and s in ("intent","dds") and axis in ("x","y","w") and r["status"]=="ok"
        target=.05 if s=="intent" else {"x":.075,"y":.025,"w":.03}[axis]
        close(float(r['target']),target)
        passed,sustained=calculate(r)
        if model=="candidate" and not passed:failed.append(r)
        pairs[(c,s,axis)][model]=r
        for g in ("all","slope" if c in actual else "level",s,axis):
            tally[(g,model)].update(n=1,strict=int(passed),sustained=int(sustained),fall=int(flag(r,'fall')))
    assert len(pairs)==132
    counts=Counter()
    for q in pairs.values():
        assert sorted(q)==["candidate","first","native"]
        assert len({r["start_sha"] for r in q.values()})==1
        counts[(flag(q["first"],"passed"),flag(q["candidate"],"passed"))]+=1
    for (g,m),t in tally.items():
        for f,value in t.items():assert value==summary[g][m][f]
    for k,n in [((1,1),'both'),((0,1),'gained'),((1,0),'lost'),((0,0),'neither')]:
        assert counts[k]==summary['all']['pairwise'][n]
    assert failed==rows(root,"new_failures")
    joints=rows(root,"new_joint");assert len(joints)==1188
    groups=defaultdict(dict)
    for j in joints:
        k=key(j);p=j["phase"];jointvals={n:float(x) for n,x in j.items() if n.endswith("_joint")}
        assert len(jointvals)==16 and min(jointvals.values())>=0
        groups[k][p]=jointvals
        label={"full":"full_","active":"","stop":"park_"}[p]
        close(sum(jointvals.values()),float(bykey[k][label+"tau2"]))
        close(max(jointvals.values()),float(bykey[k][label+"peak_joint"]))
    assert set(groups)==set(bykey)
    for d in groups.values():
        for n,v in d["full"].items():close(v,(5*d['active'][n]+d['stop'][n])/6)
    for model in ("native","first","candidate"):
        selected=[r for r in full if r["model"]==model]
        for field in ("full_tau2","full_peak_joint","full_peak_torque","tilt_sd_deg","omega_rms","stop_xy"):
            close(sum(float(r[field]) for r in selected)/132,summary["all"][model][field])
        print(model,dict(tally[('all',model)]))
    entry=rows(root,"entry")
    assert len(entry)==48
    assert len({(r["onset_s"],r["scope"],r["axis"],r["model"]) for r in entry})==48
    correct=sum(calculate(r)[0] for r in entry if r['model']=="candidate")
    print("supplemental strict",correct,"/24, joint checks",len(groups)*16, "failure records",len(failed))
    return tally
def manifest():
    file=P/"SHA256SUMS"
    for row in file.read_text(encoding="utf8").splitlines():
        h,k=row.split('  ',1)
        assert (P/k).resolve().is_relative_to(P)
        assert sha((P/k).read_bytes())==h,k
    print("verified distribution",len(file.read_text().splitlines()),"files")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("omit -O")
    arg=argparse.ArgumentParser()
    arg.add_argument("directory",nargs="?",type=Path,default=P/"recorded")
    arg.add_argument("--files",action="store_true")
    opts=arg.parse_args()
    if opts.files:manifest()
    audit(opts.directory)
