"""Verify coverage, build tables with corrected slope IDs only, and report every failure."""
from review import reasons
from suite import *
from second_test import NEW
from terrain_tests import TERRAIN
def normalized(name):
    return name+"_compiled" if name.startswith("v2_s") else name
def get(d,name):
    v=json.loads((d/"results"/(normalized(name)+".json")).read_bytes())
    assert v["name"]==normalized(name) and v["runner"]==sha(P/"suite.py")
    assert v["candidate"]==sha(d/"candidate.onnx")
    if name.startswith("v2_s"):
        card=json.loads((d/"grade"/(name+".json")).read_bytes())
        assert card["validation_script"]==sha(P/"grade_replay.py") and len(card["contact_normals"])>=1
        assert not np.allclose(card["actual_normal"],[0.,0.,1.])
    return v
def joined():
    d=verify("v2")
    pairs=[];joint=[]
    for name in NEW:
        item=get(d,name)
        assert item["settings"]==asdict(NEW[name]) and len(item["rows"])==18
        for row in item["rows"]:
            assert row["status"]=="ok"
            row["failures"]=reasons(row)
            assert row["passed"]==bool(not row["failures"])
        joint.extend(item["joint"])
        for scope in ["intent","dds"]:
            for a in "xyw":
                q={z["model"]:z for z in item["rows"] if z["scope"]==scope and z["axis"]==a}
                assert set(q)=={"native","first","candidate"}
                assert len(set(z["target"] for z in q.values()))==1
                assert len(set(z["start_sha"] for z in q.values()))==1
                pairs.append(q)
    assert len(pairs)==132
    return pairs,joint
def analyze(pairs):
    out={}
    for name in ["native","first","candidate"]:
        selected=[p[name] for p in pairs]
        base=[p["native"] for p in pairs]
        n=len(pairs)
        count=lambda k:sum(bool(q[k]) for q in selected)
        reduce=lambda k:sum(q[k]<r[k] for q,r in zip(selected,base))
        metrics=dict(n=n,direction=count("clear_sign"),sustained=count("sustained"),strict=count("passed"),fall=count("fall"),mean_absolute_fractional_error=float(np.mean([abs(1-q["v"]/q["target"]) for q in selected])),
            last_absolute_fractional_error=float(np.mean([abs(1-q["v_late"]/q["target"]) for q in selected])))
        for k in ("tau2","peak_joint","peak_torque","ripple","full_tau2","full_peak_joint","full_peak_torque","full_ripple","park_tau2","exit_excursion_m","exit_turn_rad","stop_xy","stop_yaw","omega_rms","yaw_ptp_deg","tilt_sd_deg","peak_tilt","lat_sd_mm","cross_xy","cross_yaw"):
            metrics[k]=float(np.mean([q[k] for q in selected]))
            metrics["lower_"+k]=reduce(k)
        out[name]=metrics
    out["pairwise"]={k:sum(bool(p["first"]["passed"])==a and bool(p["candidate"]["passed"])==b for p in pairs)for k,a,b in (("both",True,True),("gained",False,True),("lost",True,False),("neither",False,False))}
    return out
def by_group(pairs):
    return {g:analyze([p for p in pairs if pred(p["native"])]) for g,pred in [
        ("all",lambda x:True),("level",lambda x:not x["condition"].startswith("v2_s")),
        ("slope",lambda x:x["condition"].startswith("v2_s")),("intent",lambda x:x["scope"]=="intent"),
        ("dds",lambda x:x["scope"]=="dds"),("x",lambda x:x["axis"]=="x"),
        ("y",lambda x:x["axis"]=="y"),("w",lambda x:x["axis"]=="w")]}
def original(d):
    rows=[];joint=[]
    for name in DEFAULT_CASES:
        item=get(d,name)
        assert len(item["rows"])==(26 if name=="reference" else 12)
        assert all(x["status"]=="ok" for x in item["rows"]),name
        rows+=item["rows"];joint+=item["joint"]
    return rows,joint
def challenges(d):
    q=[];segments=[]
    for name in TERRAIN+["dynamic"]:
        item=json.loads((d/"extra"/(name+".json")).read_bytes())
        assert item["source"]==sha(P/"terrain_tests.py") and item["candidate"]==sha(d/"candidate.onnx")
        assert all(r["status"]=="ok" for r in item["rows"])
        q+=item["rows"];segments+=item["parts"]
    direct=[r for r in q if r["task"]=="direct"]
    match=[]
    for n in sorted(set(r["scene"] for r in direct)):
        a,b=[r for r in direct if r["scene"]==n]
        assert a["model"]=="native" and b["model"]=="candidate"
        match.append(dict(scene=n,exact_positions=a["pos_digest"]==b["pos_digest"],exact_actions=a["action_digest"]==b["action_digest"]))
    return q,segments,match
def quick():
    p,j=joined()
    for g,total in by_group(p).items():
        print(g, *[str((t,total[t]["n"],total[t]["strict"],total[t]["sustained"],total[t]["fall"])) for t in ("native","first","candidate")],total["pairwise"])
    for name,q in analyze(p).items():
        if name=="pairwise":continue
        print(name,*(round(q[k],4) for k in "full_tau2 full_peak_joint lower_full_tau2 lower_full_peak_joint full_peak_torque omega_rms tilt_sd_deg mean_absolute_fractional_error".split()))
    for row in [z["candidate"] for z in p if not z["candidate"]["passed"]]:
        print(row["condition"],row["axis"],row["target"],round(row["v"],4),row["failures"])
def tables():
    p,j=joined()
    d=P/"evidence"
    new=[{**z} for q in p for z in q.values()]
    write_table(d/"new_cases.csv",new)
    write_table(d/"new_joint.csv",j)
    write_table(d/"new_failures.csv",[r for r in new if r["model"]=="candidate" and r["failures"]])
    write_table(d/"new_setup.csv",[dict(condition=normalized(n),**asdict(x)) for n,x in NEW.items()])
    frozen_json(d/"new_summary.json",by_group(p))
    for ver in ("v1","v2"):
        root=verify(ver)
        rows,joint=original(root)
        for name,items in (("previous",rows),("previous_joint",joint)):write_table(d/(ver+"_"+name+".csv"),items)
        q,segs,same=challenges(root)
        for name,items in (("obstacles",q),("segments",segs),("equality",same)):write_table(d/(ver+"_"+name+".csv"),items)
        dev=[z for z in rows if z["model"]=="candidate" and z["condition"]!="reference"]
        print(ver,"retrospective",sum(z["passed"] for z in dev),len(dev),"direct identical",sum(z["exact_positions"] and z["exact_actions"] for z in same),len(same))
    assert len(j)==1188 and len(new)==396
if __name__=="__main__":
    quick()
    if "--tables" in sys.argv:tables()
