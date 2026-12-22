"""Offline end-to-end engine timing. Real helper, in-process transport, synthetic files."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from rnt.sync import SyncEngine
from tests.test_sync_v2 import InProcRemoteKernel


def run(count, repeats):
    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        src, dst = base / "src", base / "dst"
        dst.mkdir()
        sentinel = dst / "output.csv"
        sentinel.write_bytes(b"preserve")
        files = []
        for i in range(count):
            f = src / f"pkg{i // 25}" / f"m{i}.py"
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes((f"def f(): return {i}\n#".encode()).ljust(4095,b"x")+b"\n")
            files.append(f)
        kernel = InProcRemoteKernel(dst)
        engine = SyncEngine(kernel, src, str(dst))
        phases = {}
        for name in ("_scan", "get_remote_manifest_and_epoch", "_dispatch_apply"):
            original = getattr(engine, name)
            def measure(*args, fn=original, key=name, **kwargs):
                start = perf_counter()
                result = fn(*args, **kwargs)
                phases[key] = (perf_counter()-start)*1000
                return result
            setattr(engine, name, measure)
        try:
            for case in ("initial", "unchanged", "one", "burst", "chunked"):
                if case == "chunked" and count != 100:
                    continue
                rows = []
                for i in range(1 if case == "initial" else repeats):
                    changes = {"initial": count, "unchanged": 0, "one": 1,
                               "burst": max(1, count//10), "chunked": 1}[case]
                    if case == "chunked":
                        (src/"payload.bin").write_bytes(random.Random(i).randbytes(1250000))
                    elif case != "initial":
                        for f in files[:changes]:
                            f.write_bytes(f"# {case} {i} {f.name}".encode().ljust(4095,b"x")+b"\n")
                    start = perf_counter()
                    res = engine.publish()
                    elapsed = (perf_counter()-start)*1000
                    assert res.ok and res.publication.files_synced == changes
                    assert sentinel.read_bytes() == b"preserve"
                    assert (dst/files[0].relative_to(src)).read_bytes() == files[0].read_bytes()
                    rows.append(dict(total=elapsed, **phases, encoded=res.publication.bytes_sent))
                print(json.dumps(dict(files=count, case=case, n=len(rows),
                    median={k: round(median(r[k] for r in rows),2) for k in rows[0]},
                    p95_ms=round(sorted(r["total"] for r in rows)[math.ceil(.95*len(rows))-1],2),
                    samples_ms=[round(r["total"],2) for r in rows])), flush=True)
            for f in src.rglob("*"):
                if f.is_file() and ".rnt" not in f.parts:
                    assert f.read_bytes() == (dst/f.relative_to(src)).read_bytes()
        finally:
            sys.modules.pop("_rnt_sync", None)
            if str(dst) in sys.path:
                sys.path.remove(str(dst))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", type=int, default=[10,100,1000])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    for size in args.files:
        run(size, args.repeats)
