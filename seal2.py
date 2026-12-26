"""Assemble the exact second graph and record local integrity information."""
from v2 import *
from suite import verify
from datetime import datetime,timezone
def seal2():
    check_sources()
    d=P/"sealed/v2";d.mkdir(exist_ok=True,parents=True)
    param=v2params()
    frozen_json(d/"parameters.json",param)
    payload=bytes_v2(param)
    write_bytes(d/"candidate.onnx",payload)
    files="protocol.md holdout_v1.md holdout_v2.md compose.py adaptive.py rig.py obstacles.py suite.py second_test.py terrain_tests.py v2.py adapt_trials.py adapt_grid.py odometry.py calibrate.py sense.py seal2.py sealed/v1/candidate.onnx sealed/v1/parameters.json".split()
    f=d/"sealed.json"
    t=datetime.now(timezone.utc).isoformat(timespec="seconds") if not f.exists() else json.loads(f.read_bytes())["generated_utc"]
    frozen_json(f,dict(purpose="offline simulation only",generated_utc=t,
            source_sha256=sha(BASE),candidate_sha256=sha(d/"candidate.onnx"),parameters_sha256=sha(d/"parameters.json"),
            files={x:sha(P/x) for x in files},versions=dict(mujoco=mj.__version__,ort=ort.__version__,numpy=np.__version__,onnx=compose.onnx.__version__)))
    verify("v2")
    print(t,sha(d/"candidate.onnx"),len(payload))
if __name__=="__main__":seal2()
