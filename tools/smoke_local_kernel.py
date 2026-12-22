"""Run as python -m tools.smoke_local_kernel with jupyter_client and ipykernel."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from contextlib import contextmanager
from jupyter_client.manager import start_new_kernel

from rnt.config import ProjectConfig
from rnt.kernel.execution import ExecutionResult, StreamOutput
from rnt.session import InteractiveSession
from rnt.sync import StaleModuleError


class LocalKernel:
    """Exercise real IPython shell/IOPub behavior without a Kaggle connection."""

    exec_state = "idle"

    def __init__(self, client):
        self.client = client

    def execute(self, code, *, timeout=30, on_output=None, history=True):
        outputs = []
        def collect(msg):
            if msg["msg_type"] == "stream":
                outputs.append(StreamOutput(msg["content"]["name"], msg["content"]["text"]))
            if msg["msg_type"] == "error":
                raise RuntimeError(msg["content"]["evalue"])
        msg = self.client.execute_interactive(code, timeout=timeout, output_hook=collect,
                                              store_history=history, allow_stdin=False)
        return ExecutionResult(msg_id=msg["parent_header"]["msg_id"], got_reply=True,
                               got_idle=True, status=msg["content"]["status"], outputs=outputs)

    def execute_internal(self, code, *, timeout=30):
        return self.execute(code, timeout=timeout, history=False)

    execute_silent = execute_internal


@contextmanager
def run_kernel(**options):
    manager, client = start_new_kernel(**options)
    try:
        yield client
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=False)


def main():
    with TemporaryDirectory() as d, run_kernel(kernel_name="python3", cwd=d,
            env=dict(os.environ, IPYTHONDIR=str(Path(d) / "ipython"))) as client:
        src, dst = Path(d) / "src", Path(d).resolve() / "remote"
        src.mkdir()
        code = src / "rnt_smoke.py"
        code.write_text("def fit(x): return sum(x)+1")
        kernel = LocalKernel(client)
        session = InteractiveSession(kernel, ProjectConfig(remote_root=str(dst)), src)
        kernel.execute("prepared=[1,2,3]; before=id(prepared); _ack='keep'")
        _, result = session.execute_synced("import rnt_smoke; print(rnt_smoke.fit(prepared))")
        assert result.stdout.strip() == "7", result
        code.write_text("def fit(x): return sum(x)+2")
        session.publish()
        for _ in range(2):
            try:
                session.execute_synced("raise AssertionError('stale execution')")
            except StaleModuleError:
                continue
            raise AssertionError("stale module was accepted")
        _, result = session.execute_synced(
            "assert before == id(prepared) and _ack == 'keep'; print(rnt_smoke.fit(prepared))",
            reload_modules=["rnt_smoke"])
        assert result.stdout.strip() == "8", result
    print("PASS: verified publish, stale checks, reload, preserved notebook state")


if __name__ == "__main__":
    if os.name == "nt":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
