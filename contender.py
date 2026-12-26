"""Development roster. Evaluate reproducible weight assembly on nominal level ground."""
from draft import *
from endgait import park_cycle
def policy(kind="trim",step=.009):
    p=settings(bank_of(kind))
    for n in ["ccw","cw"]:p["bank"][n]["ki"]=8.
    p["coast"]=dict(step=step,rate=.24,shoulder=.089,crouch=.033,lift=.071,fade=.164,advance_rate=2.27,gain=.041,gw=4.15,minalpha=.41)
    return p
def verify(params,r,law,axis,val,T=10):
    name=compose.ORDER[0 if axis==0 else 1+2*(axis-1)+int(val<0)]
    p={**config(axis),**params["bank"][name]}
    stage=create(r.base,scaled(p,val))
    def match(s):
        old=s[41:][TO_ROBOT]*SCALE+DEFAULT
        if s[6:9].any():return stage(s)
        if closed(old):
            if params.get("coast") and math.hypot(*phase(old,.08,.01))>.03:return park_cycle(old,s,**params["coast"])
            return park(old,**params["park"])
        return r.base(s)
    m,v=trace(r,law,axis,val,T=T)
    dif=np.array([max(abs(match(o)-a)) for o,a in zip(v["obs"],v["outputs"])])
    assert dif.max()<5.e-5,(axis,val,dif.max(),dif.argmax())
    return m,v
if __name__=="__main__":
    priority()
    z=policy();r=Rig()
    law=compile_net(z)
    for axis in range(3):
        for sign in [1,-1]:
            for scale in [1.,CMD[axis]]:verify(z,r,law,axis,.05*sign*scale)
