from rig import *
import csv
def profile():
    r=Rig()
    trial=r.run(r.base,constant([0.,0.,0.],T=10),detail=True)
    print("zero",np.round(rel(trial["s"])[500],5),"heat",round(heat(trial["loads"])["tau2"],3))
    for k,z in [("q",r.origin.qpos[7:]),("v",r.origin.qvel[6:]),("targets",(DEFAULT+trial["outputs"][450:].mean(axis=0)[TO_ROBOT]*SCALE)),("tau",trial["loads"][9000:10000].mean(axis=0)),("tau2",(trial["loads"][9000:10000]**2).mean(axis=0))]:
        print(k,np.round(z,3))
    print("contacts",r.origin.ncon,flush=True)
    rows=[]
    for axis,amt in enumerate([[.08,.10,.12,.15,-.05,-.10],[.075,.10,.125,.15,.18,.20,.24,.28,.32,.36,.42,.50,-.1,-.18,-.24,-.32],
                              [.1,.15,.2,.24,.28,.35,.45,.55,-.08,-.2,-.35]]):
        for u in amt:
            v=r.run(r.base,constant(np.eye(3)[axis]*u,T=5,stop=0),detail=True)
            m=summarize(v,T=5,axis=axis,target=u)
            s=rel(v["s"]);xyz=np.mean(np.diff(s,axis=0),axis=0)*50
            q=v["obs"][50:,9:21]+DEFAULT[PER[:12]]
            rows.append(dict(axis=axis,u=u,vx=xyz[0],vy=xyz[1],w=xyz[2],hipx_std=np.std(q[:,::3],axis=0).mean(),knee_std=np.std(q[:,2::3],axis=0).mean(),**m))
            print(axis,u," ".join(f"{x:.3f}" for x in xyz),round(m["tau2"]),round(m["omega_rms"],2),flush=True)
    dest=P/"reports/maps.csv"
    with dest.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=="__main__":profile()
