"""v2 candidate selection on reused data. Unseen evaluation is a separate script."""
from adapt_trials import *
from adaptive import bytes_v2
from endgait import park_cycle,park,closed,phase
from odometry import enhance
from orbit import assess,show
def v2params():
    p=json.loads((P/"sealed/v1/parameters.json").read_bytes())
    p["tracking"]=dict(side=dict(eta=7.,amp=2.75,leak=.05,rate=.043,cap=.013,upper=.46),
                      turn=dict(eta=2.,amp=2.7,leak=.055,rate=.043,cap=.016,upper=.44))
    p["bank"]["left"]["ki"]=4.;p["bank"]["right"]["ki"]=9.
    p["bank"]["ccw"]["ki"]=3.;p["bank"]["cw"]["ki"]=3.
    return p
def inference(param):
    payload=bytes_v2(param)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session=ort.InferenceSession(payload,opt,providers=["CPUExecutionProvider"])
    return lambda s:session.run(["actions"],{"obs":s.reshape(1,57)})[0][0]
def ref(param,base,axis,u):
    p=base_params(axis,u,param)
    body=enhance(base,p,param["tracking"]["side" if axis==1 else "turn"])
    def out(s):
        if s[6:9].any():return body(s)
        a=s[41:][TO_ROBOT]*SCALE+DEFAULT
        if closed(a):
            if math.hypot(*phase(a,.08,.01))>.03:return park_cycle(a,s,**param["coast"])
            return park(a,**param["park"])
        return base(s)
    return out
def inspect_case(n,r,fn,p,sign=1):
    rows=[]
    for a in [1,2]:
        for u in [sign*.05,sign*.05*CMD[a]]:
            m,z=assess(r,fn,a,u,10,2,True)
            other=ref(p,r.base,a,u)
            dist=np.array([max(abs(other(x)-v)) for x,v in zip(z["obs"],z["outputs"])])
            # One-step comparison at the exact same observations, separate implementation.
            if dist.max()>.0001:raise ValueError(f"{n} {a} {u} {dist.max()} step={dist.argmax()}")
            q=heat(z["loads"])
            row=dict(condition=n,target=float(u),axis=AXES[a],**m,full_joint=q['peak_joint'],whole=q['tau2'],error=float(dist.max()))
            rows.append(row)
    print(n,sign,sum(m["passed"] for m in rows),*[f"{int(round(q['v']*1e3))}/{int(round(q['v_late']*1e3))}/{int(round(q['cross_xy']*100))}/{int(round(q['cross_yaw']*100))}" for q in rows],round(max(q["error"] for q in rows),7),flush=True)
    return rows
if __name__=="__main__":
    priority();p=v2params();fn=inference(p)
    names=sys.argv[1:] or ["reference","rubber132","plus4","plus2","rubber64","late15","together"]
    native=net();src=plant(Condition());rows=[]
    for n in names:
        r=Rig(DEFAULT_CASES[n],native,src)
        rows.extend(inspect_case(n,r,fn,p,1))
        if n in ["reference","plus4","rubber132"]:rows.extend(inspect_case(n,r,fn,p,-1))
    if not sys.argv[1:]:frozen_json(P/"reports/preflight_v2.json",rows)
