"""New held-back cases shared between the two previously frozen graphs and the original MLP."""
from suite import *
NEW={
    "v2_a01":Condition(mass=.75),
    "v2_a02":Condition(mass=2.85),
    "v2_a03":Condition(mass=3.6),
    "v2_a04":Condition(mass=5.25),
    "v2_a05":Condition(friction=.52),
    "v2_a06":Condition(friction=.79),
    "v2_a07":Condition(friction=1.18),
    "v2_a08":Condition(friction=1.46),
    "v2_b01":Condition(sensor=True,delay=7),
    "v2_b02":Condition(sensor=True,delay=13),
    "v2_b03":Condition(noise=.005,seed=31055),
    "v2_b04":Condition(initial_yaw=-math.pi/4,warmup=7.16),
    "v2_b05":Condition(condim=6,roll_friction=.0025,damping=.011),
    "v2_b06":Condition(gravity_scale=1.05,torque_scale=.86),
    "v2_c01":Condition(friction=.76,mass=2.6,sensor=True,delay=7),
    "v2_c02":Condition(friction=1.15,mass=1.2,sensor=True,delay=3,noise=.0014,seed=4184),
    "v2_c03":Condition(friction=1.21,mass=3.0,warmup=5.12,damping=.013,initial_yaw=1.21),
    "v2_c04":Condition(friction=.91,mass=1.8,warmup=3.52,noise=.0024,delay=8,damping=.015,seed=472),
    "v2_s01":Condition(slope=math.radians(.8)),
    "v2_s02":Condition(slope=-math.radians(.8)),
    "v2_s03":Condition(slope=math.radians(1.6),initial_yaw=math.pi/2),
    "v2_s04":Condition(slope=-math.radians(1.6),initial_yaw=math.pi/2)}
def run(keys):
    priority();check_sources()
    d=verify("v2");d1=verify("v1")
    manifest=json.loads((d/"sealed.json").read_bytes())
    assert manifest["files"]["second_test.py"]==sha(Path(__file__))
    assert manifest["files"]["suite.py"]==sha(P/"suite.py")
    nn={"native":net(),"first":net(d1/"candidate.onnx"),"candidate":net(d/"candidate.onnx")}
    src=plant(Condition())
    for name in keys:simulate_case(d,name,NEW[name],nn,src)
if __name__=="__main__":run(sys.argv[1:] or list(NEW))
