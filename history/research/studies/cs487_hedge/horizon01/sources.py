"""Pin and verify the archived inputs and the exact supplemental HTTP responses."""
import argparse
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(study):
    model_lock=read_json(study/"protocol05/LOCK.json")["inputs_sha256"]
    old_audit=read_json(study/"walkforward01/audit.json")
    old_hashes=old_audit["verified_files_sha256"]
    assert old_audit["status"]=="passed"
    follow=study/"walkforward01/inputs/followup"
    core=("protocol05/PROTOCOL05.md","protocol05/LOCK.json","walkforward01/weekly.csv","walkforward01/results.json",
          "walkforward01/jan8.json","walkforward01/audit.json","data01/derived/closes_hourly.csv",
          "data01/derived/release_calendar.csv","data01/derived/weeks.csv","data01/raw/cftc/tff_futures_only_133741.json")
    hashes={rel:sha(study/rel) for rel in core}
    assert all(hashes["walkforward01/"+name]==old_hashes[name] for name in ("weekly.csv","results.json","jan8.json"))
    for name in ("closes_hourly.csv","release_calendar.csv","weeks.csv"):
        rel="data01/derived/"+name
        assert hashes[rel]==model_lock["study/"+rel]
    assert hashes["protocol05/PROTOCOL05.md"]==model_lock["design"]
    for f in (follow/"frozen/bootstrap.py",follow/"weekly.csv"):
        rel=f.relative_to(follow).as_posix()
        hashes[f.relative_to(study).as_posix()]=sha(f)
        assert sha(f)==model_lock["followup/"+rel]
    for meta in sorted((follow/"raw").rglob("*.source.json")):
        f=meta.with_name(meta.name.removesuffix(".source.json"))
        assert sha(f)==read_json(meta)["sha256"]==model_lock["followup/"+f.relative_to(follow).as_posix()]
        for v in (meta,f):
            hashes[v.relative_to(study).as_posix()]=sha(v)
    extra={}
    for meta in sorted((HERE/"inputs/coinbase").glob("*.source.json")):
        f=meta.with_name(meta.name.removesuffix(".source.json")+".json")
        record=read_json(meta)
        assert sha(f)==record["sha256"] and len(f.read_bytes())==record["bytes"] and record["status"]==200
        for v in (meta,f):
            extra[v.relative_to(HERE).as_posix()]=sha(v)
    assert len(extra)==10
    return {"design_sha256":sha(HERE.parent/"protocol06/PROTOCOL06.md"),"study_relative_sha256":hashes,
            "supplement_relative_sha256":extra}


def check(study):
    lock=read_json(HERE/"SOURCE_MANIFEST.json")
    assert inventory(study)==lock,"An archived source, new design or supplemental response changed"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,default=HERE.parent)
    p.add_argument("--create",action="store_true")
    a=p.parse_args()
    if a.create:
        snapshot=inventory(a.study)
        with (HERE/"SOURCE_MANIFEST.json").open("x",encoding="utf-8") as h:
            json.dump(snapshot,h,indent=2)
            h.write("\n")
        print(len(snapshot["study_relative_sha256"]),"prior files and",len(snapshot["supplement_relative_sha256"]),"supplemental files pinned")
    else:
        check(a.study)
        print("Pinned inputs matched")
