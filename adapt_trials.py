"""Original holdouts are now v2 development, disclosed explicitly in the experiment notes."""
from suite import *
from orbit import config,assess,show
from stance import FB,LR
from select_flat import scaled
from odometry import enhance
def base_params(axis,u,params):
    name=compose.ORDER[1+2*(axis-1)+int(u<0)]
    return scaled({**config(axis),**params['bank'][name]},u)
def sim(r,axis,u,gains,T=6,params=None):
    if params is None:params=json.loads((P/"sealed/v1/parameters.json").read_bytes())
    p=base_params(axis,u,params)
    if 'ki' in gains:p["ki"]=gains["ki"]
    law=enhance(r.base,p,gains)
    m,v=assess(r,law,axis,u,T=T,record=True)
    kk=(v["outputs"][:,2:12:3]*.25+.65*FB)@FB/4
    m.update(kend=float(kk[-50:].mean()),kpeak=float(kk.max()),ksd=float(kk[-100:].std()),kmin=float(kk.min()))
    s=v["s"];co=np.cos(s[:-1,5]);sn=np.sin(s[:-1,5])
    x=co*s[:-1,6]+sn*s[:-1,7]
    y=co*s[:-1,7]-sn*s[:-1,6]
    m["sx"]=float(x[-125:].mean());m["sy"]=float(y[-125:].mean());m["sw"]=float(s[-125:,11].mean())
    return m
def configs(axis):
    return ([dict(eta=x,rate=.045,leak=.06) for x in [2.,5.,9.]] if axis==1 else
            [dict(eta=x,rate=.045,leak=.1,ki=i) for x,i in [(1.2,8.),(3.,8.),(1.2,0.),(3.,0.)]])
def run(axis):
    priority();d=verify("v1");params=json.loads((d/"parameters.json").read_bytes())
    rows=[];stock=net();src=plant(Condition());t0=time.time()
    for name in ["reference","plus4","plus2","rubber132","rubber64","together","late15"]:
        r=Rig(DEFAULT_CASES[name],stock,src)
        for u in [.05,float(.05*CMD[axis])]:
            for g in configs(axis):
                m=sim(r,axis,u,g,T=6,params=params)
                rows.append(dict(name=name,target=u,g=g,**m))
        print(name,round(time.time()-t0,1),*[show(q,"v sy sw sx kend omega_rms") for q in rows[-len(configs(axis))*2:-len(configs(axis))]],flush=True)
    frozen_json(P/"reports"/f"adapt_{AXES[axis]}.json",rows)
if __name__=="__main__":run(int(sys.argv[1]))
