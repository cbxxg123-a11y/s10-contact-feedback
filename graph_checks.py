"""Independent integrity and CPU checks for the two standalone ONNX files. No I/O except local assets."""
from suite import *
from adaptive import bytes_v2
import onnx
def session(path,level):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    opt.graph_optimization_level=level
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])
def probe(session,s):
    return session.run(["actions"],{"obs":s.reshape(1,57)})[0][0]
def test():
    rng=np.random.default_rng(61073)
    base=onnx.load(str(BASE))
    opts=[ort.GraphOptimizationLevel.ORT_DISABLE_ALL,ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,ort.GraphOptimizationLevel.ORT_ENABLE_ALL]
    testsets=[]
    for i in range(2048):
        u=rng.standard_normal(57).astype(np.float32)
        u[:6]*=.06;u[5]=-1.;u[6:9]=0;u[9:41]*=.1;u[21:25]=0
        a=i%3
        if i<1024:u[6+a]=rng.choice([-1,1])*rng.uniform(.101,1.45)
        elif i<1408:u[6:9]=0.
        elif i<1696:u[6+a]=.05;u[5]=-.86
        else:u[6+a]=rng.choice([-1,1])*rng.uniform(.02,.075)
        testsets.append(u)
    for ver,builder in [("v1",compose.serialize),("v2",bytes_v2)]:
        d=verify(ver);spec=json.loads((d/"parameters.json").read_bytes())
        path=d/"candidate.onnx";payload=builder(spec)
        assert payload==path.read_bytes()
        m=onnx.load(str(path));onnx.checker.check_model(m,full_check=True)
        for src,dst in zip(base.graph.initializer,m.graph.initializer):
            assert src.SerializeToString(deterministic=True)==dst.SerializeToString(deterministic=True)
        for name in ("input","output"):
            r=getattr(m.graph,name)
            assert len(r)==1 and r[0]==getattr(base.graph,name)[0]
        assert all(n.domain in ["","ai.onnx"] for n in m.graph.node)
        assert all(not a.external_data for a in m.graph.initializer)
        assert len(m.graph.node)>len(base.graph.node)
        import copy
        for i,node in enumerate(base.graph.node):
            n=copy.deepcopy(m.graph.node[i])
            if i==6:n.output[0]="actions"
            assert node==n
        report=dict(bytes=len(payload),nodes=len(m.graph.node),sha=sha(path),allocator="CPUExecutionProvider",unchanged_core=len(base.graph.node),original_tensors=len(base.graph.initializer),
           original_ir=int(m.ir_version),opset=int(m.opset_import[0].version),random_seed=61073,tests=[])
        for opt in opts:
            nn=session(path,opt);old=session(BASE,opt)
            early=0;other=0;changed=0;maximum=0.;positive=[]
            for i,s in enumerate(testsets):
                y=probe(nn,s);y0=probe(old,s)
                assert y.shape==(16,) and y.dtype==np.float32
                assert np.isfinite(y).all()
                if i<1696:
                    assert np.array_equal(y,y0),(i,max(abs(y-y0)))
                    if i<1024:early+=1
                    else:other+=1
                else:
                    positive.append(y)
                    changed+=int(not np.array_equal(y,y0))
            assert early==1024 and other==672 and changed==352
            if opt==opts[0]:ref=np.array(positive)
            maximum=float(abs(ref-np.array(positive)).max())
            assert maximum<1e-4
            report["tests"].append(dict(optimizer=str(opt).split(".")[-1],native_large=early,native_idle=384,native_tilt=288,modified=changed,optimized_delta=maximum))
        frozen_json(d/"graph.json",report)
        print(ver,len(payload),len(m.graph.node),len(testsets),"x",len(opts),"max diff",maximum,flush=True)
def time_probe(batch=3000):
    # Distribution on this test computer. Deliberately not a deadline guarantee.
    r=Rig()
    regs={"native":r.base,"v1":net(verify("v1")/"candidate.onnx"),"v2":net(verify("v2")/"candidate.onnx")}
    obs=r.run(regs["v2"],constant([0,.05,0]),detail=True)["obs"]
    report={}
    for name,fn in regs.items():
        for s in obs[:160]:fn(s)
        ns=[]
        for i in range(batch):
            s=obs[i%len(obs)]
            t=time.perf_counter_ns()
            fn(s)
            ns.append(time.perf_counter_ns()-t)
        a=np.array(ns)*1e-3
        report[name]=dict(count=len(ns),p50_us=float(np.median(a)),p95_us=float(np.percentile(a,95)),p99_us=float(np.percentile(a,99)),peak_us=float(max(a)))
    print("timings",json.dumps(report))
    return report
if __name__=="__main__":
    priority();test()
    if "--time" in sys.argv:time_probe()
