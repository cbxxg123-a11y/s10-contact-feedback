"""Deterministic tests for paired comparisons. No control commands sent to a device."""
from rig import *
def terrain_model(name):
    if name=="track":
        path=FLAT.with_name("S10_track.xml")
        return mj.MjModel.from_xml_path(str(path))
    import xml.etree.ElementTree as et
    t=et.parse(FLAT)
    root=t.getroot()
    for compiler in root.findall("compiler"):
        if compiler.get("meshdir"):
            compiler.set("meshdir",(FLAT.parent/compiler.get("meshdir")).resolve().as_posix()+"/")
    world=root.find("worldbody")
    def add(x1,x2,h,z0=-.02,angle=0.,y=-2.5,wide=2):
        # The top of each level tread is h, the front face is at x1.
        et.SubElement(world,"geom",type="box",name=f"bench_box_{len(world)}",
             size=f"{(x2-x1)/2} {wide} {(h-z0)/2}",pos=f"{(x1+x2)/2} {y} {(h+z0)/2}",
             quat=f"{math.cos(angle/2)} 0 {-math.sin(angle/2)} 0")
    if name.startswith("ledge_"):
        _,km=name.split("_")
        add(.74,5.,int(km)*.001)
    elif name.startswith("bar_"):
        _,km=name.split("_");add(.74,.92,int(km)*.001)
    elif name.startswith("near_"):
        _,km=name.split("_");add(.435,3.,int(km)*.001)
    elif name.startswith("stairs_"):
        _,km=name.split("_")
        for i in range(4):add(.74+i*.36,5. if i==3 else .74+(i+1)*.36,(i+1)*int(km)*.001)
    elif name.startswith("ramp_"):
        _,deg=name.split("_");angle=math.radians(float(deg))
        # Tilt 3.6 m of a box about its centre, set the left end flush.
        add(.74,4.34,1.8*math.sin(angle)+.06*(1.-math.cos(angle)),1.8*math.sin(angle)-.06*(1.+math.cos(angle)),angle)
    else:raise ValueError("unrecognised terrain "+name)
    return mj.MjModel.from_xml_string(et.tostring(root,encoding="unicode"))
def verify_track():
    ref=json.loads((P/"store/track_sha.json").read_bytes())
    assert len(ref)==2185
    for f,h in ref.items():
        path=(P/"store/sdk"/f).resolve()
        assert path.is_relative_to((P/"store/sdk").resolve()) and sha(path)==h,f
    return len(ref)
