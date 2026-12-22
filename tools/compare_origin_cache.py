"""Alternate cache-enabled and uncached module inspections on the same warm tree."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys

from rnt.sync import SyncEngine
from tests.test_sync_v2 import InProcRemoteKernel


def compare(count, pairs=6):
    with TemporaryDirectory() as tmp:
        src = Path(tmp).resolve() / "src"
        dst = src.with_name("dst")
        for folder in (src, dst):
            folder.mkdir()
            for i in range(count):
                (folder / f"mod{i}.py").write_bytes(f"# {i}".encode().ljust(4096,b"x"))
        engine = SyncEngine(InProcRemoteKernel(dst), src, str(dst))
        engine.publish()
        helper = sys.modules["_rnt_sync"]
        cached = helper._rnt_import_origin
        rows = {"uncached": [], "cached": []}
        try:
            for pair in range(pairs):
                order = ["uncached", "cached"]
                if pair % 2:
                    order.reverse()
                for mode in order:
                    helper._rnt_import_origin = cached if mode == "cached" else cached.__wrapped__
                    content = f"# {mode} {pair}".encode().ljust(4096,b"x")
                    (src / "mod0.py").write_bytes(content)
                    start = perf_counter()
                    res = engine.publish()
                    rows[mode].append(round((perf_counter()-start)*1000, 2))
                    assert res.publication.files_synced == 1
                    assert (dst / "mod0.py").read_bytes() == content
            print(json.dumps(dict(files=count, samples_ms=rows,
                                  medians_ms={k: median(v) for k,v in rows.items()})),flush=True)
        finally:
            sys.modules.pop("_rnt_sync",None)
            sys.path.remove(str(dst))


if __name__ == "__main__":
    for size in (10,100,1000):
        compare(size)
