"""Copy a hash-pinned set from a local original source tree. No git or internet access."""
from pathlib import Path,PurePosixPath
import os,hashlib,re,json,sys,argparse
P=Path(__file__).resolve().parent
PIN="603206852b92bdc9c7214ce55c9b5b28efe434b5"
def sdk_set():
    pairs={p[4:]:h for p,h in json.loads((P/"store/integrity.json").read_bytes()).items() if p.startswith("sdk/")}
    track=json.loads((P/"store/track_sha.json").read_bytes())
    assert len(pairs)==42 and len(track)==2185
    assert not set(track).intersection(pairs)
    return {**pairs,**track}
def no_escape(base,name):
    p=PurePosixPath(name)
    if not p.parts or p.is_absolute() or not re.fullmatch(r"[a-zA-Z0-9_ /.\-]+",name) or ".." in p.parts:
        raise ValueError("unsafe path")
    path=base.joinpath(*p.parts)
    if not path.resolve().is_relative_to(base.resolve()):raise ValueError("path escape")
    return path
def digest(path):
    with path.open("rb") as file:return hashlib.file_digest(file,"sha256").hexdigest()
def attach(src,where=P/"store/sdk"):
    if not __debug__:raise RuntimeError("use Python without -O")
    src=Path(src).resolve(strict=True);where=Path(where)
    if not where.resolve().is_relative_to(P):raise ValueError("target not inside checkout")
    pending=[];files=sdk_set()
    for name,expect in files.items():
        start=no_escape(src,name)
        if not start.is_file() or digest(start)!=expect:
            raise ValueError("need unmodified upstream bytes at "+PIN+" (preserve LF): "+name)
        output=no_escape(where,name)
        if output.exists():
            if digest(output)!=expect:raise ValueError("existing file differs: "+name)
        else:pending.append((start,output,expect))
    for src,dest,expect in pending:
        b=src.read_bytes()
        if hashlib.sha256(b).hexdigest()!=expect:raise ValueError("file changed during copy")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f:f.write(b)
    print("pinned files verified",len(files),"new files",len(pending))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk",type=Path,help="path to the root folder of sdk_deploy, at "+PIN)
    attach(parser.parse_args().sdk)
