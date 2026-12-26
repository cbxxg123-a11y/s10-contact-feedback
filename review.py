"""Summarise every paired condition, not a selection of working trials."""
from suite import *
def reasons(x):
    if x.get("status")!="ok":return "unavailable"
    if not x["target"]:return "idle"
    if x["passed"]:return ""
    return "/".join([k for k,v in (
        ("mean",not .75<=x["v"]/x["target"]<=1.25),("late",not .75<=x["v_late"]/x["target"]<=1.25),
        ("direction",x["positive_s"]<8),("lateral",x["cross_xy"]>.1),("heading",x["cross_yaw"]>.1),
        ("stop",x["stop_xy"]>.03 or x["stop_yaw"]>.03),("fall",x["fall"])) if v])
def rows(version):
    return [q for f in (P/"sealed"/version/"results").glob("*.json") for q in json.loads(f.read_bytes())["rows"]]
def compact_triage(version="v1",just_failures=True):
    allrows=rows(version)
    for name in sorted({v["condition"] for v in allrows}):
        rr=[v for v in allrows if v["condition"]==name and v["model"]=="candidate" and v["target"]>0]
        if just_failures and all(v["passed"] for v in rr):continue
        print(name,*[(v["axis"]+str(round(1e3*v["target"])),round(1.e3*v.get("v",0),1),round(1.e3*v.get("v_late",0),1),
           round(100*v.get("cross_xy",0),1),round(100*v.get("cross_yaw",0),1),reasons(v)) for v in rr if not just_failures or not v["passed"]])
    for model in ("candidate","native"):
        rr=[v for v in allrows if v["condition"]!="reference" and v["model"]==model and v["target"]>0]
        print(model,len(rr),*[sum(v.get(k,False) for v in rr) for k in ("clear_sign","sustained","passed","fall")])
if __name__=="__main__":compact_triage(sys.argv[1] if len(sys.argv)>1 else "v1")
