"""Offline-only reproduction of the two sealed comparisons. No live input, outputs or network."""
import os,sys,argparse
if not __debug__:raise RuntimeError("verification needs assertions. Omit -O.")
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import suite,graph_checks,grade_replay,second_test,terrain_tests,metrics,entry_probe
from rig import P,BASE,sha,check_sources,net,constant,Rig,summarize,json,np,mj,ort
def integrity():
    check_sources()
    for version in ("v1","v2"):
        d=suite.verify(version);card=json.loads((d/"sealed.json").read_bytes())
        for path,h in card['files'].items():
            assert (P/path).resolve().is_relative_to(P) and sha(P/path)==h,path
    print("verified seals, versions here",sys.version.split()[0],np.__version__,mj.__version__,ort.__version__,flush=True)
def smoke():
    graph_checks.test()
    r=Rig()
    models={"native":r.base, "first":net(suite.verify("v1")/"candidate.onnx"),"candidate":net(suite.verify("v2")/"candidate.onnx")}
    for scope,a,u in suite.basic_cases(False):
        cmd=constant(np.eye(3)[a]*u)
        results=[summarize(r.run(f,cmd,log=False),axis=a,target=u) for f in models.values()]
        print(scope,"xyw"[a],"target",round(u,5),"averages",*(round(z['v'],6) for z in results),
              "V2 strict",results[-1]['passed'],flush=True)
        assert results[-1]["passed"]
def new():
    plane=[k for k in second_test.NEW if not k.startswith("v2_s")]
    grade=[k for k in second_test.NEW if k.startswith("v2_s")]
    assert (len(plane),len(grade))==(18,4)
    second_test.run(plane)
    grade_replay.main(grade)
    metrics.quick()
def previous():
    for v in ("v1","v2"):suite.main(v,list(suite.DEFAULT_CASES))
def obstacles():
    for version in ("v1","v2"):
        d=suite.verify(version);nn=suite.laws(version)
        for name in terrain_tests.TERRAIN+["dynamic"]:
            terrain_tests.test_terrain(d,nn,name)
def compare():
    # Exact bytes can depend on CPU, math libraries, and ORT version.
    # Report deviations and leave all output on disk, never edit reference values.
    reference=P/"recorded"
    expected=sorted(reference.glob("*.csv"))+sorted(reference.glob("*.json"))
    if not expected:raise ValueError("missing recorded/")
    diffs=[]
    for f in expected:
        path=P/"evidence"/f.name
        if not path.is_file() or sha(f)!=sha(path):diffs.append(f.name)
    print("reports exactly reproduced",len(expected)-len(diffs),"/",len(expected),flush=True)
    if diffs:raise SystemExit("Different files, inspect before using the result: "+", ".join(diffs))
def tables():
    metrics.tables()
    compare()
def main():
    stages={"smoke":smoke,"new":new,"previous":previous,"obstacles":obstacles,"entry":entry_probe.main,"tables":tables}
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage",choices=[*stages,"all","compare"],nargs="?",default="smoke")
    how=arg.parse_args().stage
    suite.priority();integrity()
    if how=="compare":compare()
    else:
        for k,fun in stages.items():
            if how in ("all",k):
                print("running",k,flush=True);fun()
if __name__=="__main__":main()
