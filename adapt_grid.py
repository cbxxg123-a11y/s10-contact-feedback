from adapt_trials import *
def cases(axis):
    if axis==1:
        return [dict(eta=eta,amp=amp,leak=.05,rate=.043,cap=.013,upper=.50) for eta,amp in [(4.,1.55),(6.,1.55),(4.,2.35),(6.,2.35),(8.,2.35),(6.,3.4)]]
    return [dict(eta=eta,amp=amp,leak=.055,rate=.043,cap=.016,upper=.46,ki=ki) for eta,amp,ki in [(1.7,1.5,8.),(2.5,1.5,3.),(2.,2.5,0.),(1.,2.5,8.),(2.,3.5,3.),(3.,1.,0.)]]
def evaluate_grid(axis,settings,tag,names,T=6,sign=1):
    priority();d=verify("v1");params=json.loads((d/"parameters.json").read_bytes())
    base=net();src=plant(Condition());t0=time.time()
    path=P/"reports"/(tag+"_"+AXES[axis]+".jsonl")
    with path.open("x",encoding="utf-8") as out:
        for name in names:
            r=Rig(DEFAULT_CASES[name],base,src)
            for u in [.05*sign,float(.05*CMD[axis])*sign]:
                for i,g in enumerate(settings):
                    m=sim(r,axis,u,g,T=T,params=params)
                    q=dict(name=name,target=u,config=i,g=g,**m)
                    out.write(json.dumps(q)+"\n")
            out.flush();print(name,round(time.time()-t0,1),flush=True)
def read_grid(tag,axis):
    f=P/"reports"/(tag+"_"+AXES[axis]+".jsonl")
    return [json.loads(z) for z in f.read_bytes().splitlines(keepends=True) if z.endswith(b"\n")]
def describe(tag,axis,verbose=0):
    q=read_grid(tag,axis)
    for choice in sorted(set(x["config"] for x in q)):
        a=[v for v in q if v["config"]==choice]
        def k(z):
            return max(abs(z["v"]/z["target"]-1),abs(z["v_late"]/z["target"]-1),z["cross_xy"]*2.5,z["cross_yaw"]*2.5)
        print(choice,len(a),sum(k(z)>.25 for z in a),*[round(x,3) for x in (np.mean([k(z) for z in a]),max(k(z) for z in a),max(z['omega_rms'] for z in a),max(z['peak_joint'] for z in a))],*(str((z['name'],round(z['target']*1000),round(z['v']*1000),round(z['v_late']*1000))) for z in sorted(a,key=k,reverse=True)[:verbose]))
if __name__=="__main__":
    u=int(sys.argv[1]); evaluate_grid(u,cases(u),"adapt_amp",["reference","plus4","plus2","rubber132","rubber64","together","late15"])
