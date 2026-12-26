"""Freeze an offline contender and its test plan before any holdout simulations."""
from contender import *
from datetime import datetime,timezone
def seal(dest,params,description,protocol,sources):
    dest.mkdir(parents=True,exist_ok=True)
    f=dest/"candidate.onnx";spec=dest/"parameters.json";card=dest/"sealed.json"
    frozen_json(spec,params)
    data=compose.serialize(json.loads(spec.read_bytes()))
    if f.exists():assert f.read_bytes()==data
    else:
        with f.open("xb") as w:w.write(data)
    info=dict(purpose="offline simulation only",description=description,
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds") if not card.exists() else json.loads(card.read_bytes())["generated_utc"],
        source_sha256=sha(BASE),candidate_sha256=sha(f),parameters_sha256=sha(spec),
        files={z:sha(P/z) for z in sources+protocol},versions=dict(mujoco=mj.__version__,ort=ort.__version__,numpy=np.__version__,onnx=compose.onnx.__version__))
    frozen_json(card,info)
    print(info["generated_utc"],info["candidate_sha256"],info["parameters_sha256"],flush=True)
if __name__=="__main__":
    check_sources()
    sources="compose.py contender.py draft.py coast.py endgait.py orbit.py select_flat.py refine.py probe_gait.py stance.py rig.py release_test.py obstacles.py".split()
    seal(P/"sealed/v1",policy(),"Fixed gait, second/third harmonics, gyro correction, release taper",["protocol.md","holdout_v1.md"],sources)
