"""Fixture correction. Recompile the tilted floor and verify engine-side normals.
The 24 runs under the old 'v2_sNN' names are invalid, never pool them.
"""
from second_test import *
import xml.etree.ElementTree as et
from dataclasses import replace
def incline(c):
    root=et.parse(FLAT).getroot()
    comp=next(e for e in root.findall('compiler') if e.get("meshdir"))
    comp.set("meshdir",(FLAT.parent/comp.get("meshdir")).resolve().as_posix()+"/")
    floor=root.find("worldbody/geom[@name='floor']")
    assert c.slope and floor.get("type")=="plane"
    floor.set("quat",f"{math.cos(.5*c.slope):.17g} 0 {-math.sin(.5*c.slope):.17g} 0")
    m=mj.MjModel.from_xml_string(et.tostring(root,encoding="unicode"))
    return m
def inspect_normal(m):
    d=mj.MjData(m);mj.mj_forward(m,d)
    i=m.geom("floor").id
    return d.geom_xmat[i].reshape((3,3))[:,2].copy()
def probe(c,src,base):
    test=plant(c,src);native=plant(c)
    expect=np.array([-math.sin(c.slope),0.,math.cos(c.slope)])
    axis=inspect_normal(test);flat=inspect_normal(native)
    assert np.allclose(axis,expect,atol=1e-12,rtol=0.)
    assert np.allclose(flat,[0.,0.,1.]) and not np.allclose(flat,expect)
    rig=Rig(c,base,src)
    d=rig.origin;i=rig.model.geom("floor").id
    normals=[]
    for ct in d.contact:
        if i==ct.geom1:normals.append(ct.frame[:3].tolist())
        elif i==ct.geom2:normals.append((-ct.frame[:3]).tolist())
    assert len(normals)>0 and np.allclose(normals,expect,atol=1e-8,rtol=0.),normals
    return dict(grade_degrees=math.degrees(c.slope),input_quat=test.geom("floor").quat.tolist(),initial_normal=flat.tolist(),
         initial_sameframe=int(native.geom_sameframe[native.geom("floor").id]),rebuilt_sameframe=int(test.geom_sameframe[i]),
         actual_normal=axis.tolist(),contact_normals=normals,standing_rpy=rig.start[3:6].tolist())
def main(keys):
    priority();check_sources();d=verify("v2");d1=verify("v1")
    nn={"native":net(),"first":net(d1/"candidate.onnx"),"candidate":net(d/"candidate.onnx")}
    for name in keys:
        assert name.startswith("v2_s")
        c=NEW[name]
        src=incline(c)
        spec=probe(c,src,nn["native"]);spec.update(validation_script=sha(Path(__file__)),replaces=name)
        frozen_json(d/"grade"/(name+".json"),spec)
        print(name,spec["actual_normal"],len(spec["contact_normals"]),flush=True)
        simulate_case(d,name+"_compiled",c,nn,src)
if __name__=="__main__":
    main(sys.argv[1:] or [k for k in NEW if k.startswith("v2_s")])
