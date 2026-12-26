"""Only factory-level development trials. Synthesis options recorded independently of evaluation."""
from coast import *
import compose
def compact(p):return {k:float(round(p.get(k,0.),8)) for k in compose.COLS}
def bank_of(kind="scan",digits=8):
    bank={}
    for axis in [1,2]:
        for sign in [1,-1]:
            name=("y" if axis==1 else "w")+("pos" if sign>0 else "neg")
            code=compose.ORDER[1+2*(axis-1)+int(sign<0)]
            path=next((P/"reports").glob(f"{kind}_{name}_*.jsonl"))
            bank[code]=leaders(path,1)[0]["p"]
    return bank
def settings(bank,park=None):
    bank={name:compact(p) for name,p in bank.items()}
    bank["roll"]=compact(dict(k=.39,h=.028,f=2.,expo=1.,gw=.8))
    park=park or dict(step=.022,rate=.23,shoulder=.11,crouch=.042)
    return {"bank":bank,"b":.08,"ps":.01,"park":park}
def compile_net(params,save=None):
    a=compose.serialize(params)
    if save is not None:
        if save.exists():assert save.read_bytes()==a
        else:save.write_bytes(a)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session=ort.InferenceSession(a,opt,providers=["CPUExecutionProvider"])
    return lambda s:session.run(["actions"],{"obs":s.reshape(1,57)})[0][0]
def trace(r,law,axis,target,T=10,stop=2,show=True):
    m,v=assess(r,law,axis,target,T,stop,True)
    t=heat(v["loads"]);d0=v["s"][round(T*50):]
    if show:
        print(axis,round(target,4),*[round(m[x],4) for x in ("v","v_late","cross_xy","cross_yaw","omega_rms","stop_xy")],
           *[round(t[x],2) for x in ("tau2","peak_joint","peak_torque")],("pass" if m["passed"] else "fail"),flush=True)
    return m,v
def check(settings,r,law):
    p=settings["bank"]
    for j,name in enumerate(compose.ORDER[1:]):
        axis=1+j//2;sign=1 if j%2==0 else -1
        z=p[name].copy();z.update(kfb=0.,yc0=0.,gyint=0.,damp=.18,b=.08,ps=.01)
        for target in [sign*.05,sign*.05*CMD[axis]]:
            control=law_park(create(r.base,scaled(z,target)),**settings["park"])
            m,v=trace(r,law,axis,target,T=3,stop=1,show=False)
            error=np.array([max(abs(control(s)-a)) for s,a in zip(v["obs"],v["outputs"])])
            print(name,target,np.max(error),np.argmax(error),flush=True)
            assert error.max()<.0001
if __name__=="__main__":
    priority()
    kind=sys.argv[1] if len(sys.argv)>1 else "scan"
    obj=settings(bank_of(kind));law=compile_net(obj)
    print(len(compose.serialize(obj)),len(compose.build(obj).graph.node),flush=True)
    r=Rig()
    check(obj,r,law)
    for axis in range(3):
        for sign in (1,-1):
            for scale in [1.,CMD[axis]]:trace(r,law,axis,.05*scale*sign)
