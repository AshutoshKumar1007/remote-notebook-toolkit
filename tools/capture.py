"""rnt capture — discovery tool for Kaggle's internal (`/api/i/`) endpoints.

Opens a Kaggle notebook in a persistent Playwright profile and PASSIVELY records every
`/api/i/` request/response and WebSocket URL+frames while you drive the UI (start session,
pick accelerator, add data, stop session, ...). Re-run it whenever Kaggle changes shapes.

Dumps to scratch/captured_traffic.json. Secrets (cookies/XSRF/JWT) are redacted by default;
keep scratch/ gitignored anyway.

    pip install playwright && playwright install chromium
    python tools/capture.py --notebook-url https://www.kaggle.com/code/<user>/<nb>/edit
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

DEFAULT_PROFILE = os.path.expanduser("~/.config/rnt/browser")
DEFAULT_OUT = "scratch/captured_traffic.json"
DEFAULT_FILTERS = ["/api/i/"]
MAX_BODY_CHARS = 200_000
SENSITIVE_HEADERS = {"cookie", "set-cookie", "authorization", "x-xsrf-token"}
JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


def redact_text(s, enabled):
    if s is None or not enabled:
        return s
    return JWT_RE.sub("<JWT>", s)


def redact_headers(headers, enabled):
    out = {}
    for k, v in headers.items():
        out[k] = f"<redacted len={len(v)}>" if (enabled and k.lower() in SENSITIVE_HEADERS) \
            else redact_text(v, enabled)
    return out


def clip(s):
    if s is None:
        return None, False
    return (s[:MAX_BODY_CHARS], True) if len(s) > MAX_BODY_CHARS else (s, False)


def run(args) -> int:
    filters = args.filter or DEFAULT_FILTERS
    if args.include_v1:
        filters = list(filters) + ["/api/v1/"]
    redact = not args.no_redact
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.profile).mkdir(parents=True, exist_ok=True)

    http_records, ws_records = [], []

    def matches(url):
        return any(f in url for f in filters)

    def on_response(response):
        try:
            url = response.url
            if not matches(url):
                return
            req = response.request
            ct = (response.headers or {}).get("content-type", "")
            is_binary = ("proto" in ct or "grpc" in ct) and "json" not in ct
            body_text = body_b64 = None
            truncated = False
            try:  # capture body for ALL statuses (errors/cancels included)
                if is_binary:
                    body_b64 = base64.b64encode(response.body()).decode()
                else:
                    body_text, truncated = clip(redact_text(response.text(), redact))
            except Exception as e:
                body_text = f"<body unavailable: {e}>"
            post = None
            try:
                post, _ = clip(redact_text(req.post_data, redact))
            except Exception:
                pass
            http_records.append({
                "method": req.method, "url": redact_text(url, redact),
                "path": urlsplit(url).path, "status": response.status,
                "request_headers": redact_headers(req.headers, redact), "request_body": post,
                "response_content_type": ct, "response_binary": is_binary,
                "response_body": body_text, "response_body_b64": body_b64,
                "response_truncated": truncated, "ts": time.time(),
            })
            print(f"  [http {response.status} {'proto' if is_binary else 'json'}] "
                  f"{req.method} {urlsplit(url).path}")
        except Exception as e:
            print(f"  [response handler error] {e}", file=sys.stderr)

    def on_ws(ws):
        rec = {"url": redact_text(ws.url, redact), "frames": []}
        ws_records.append(rec)
        print(f"  [ws open] {rec['url']}")

        def add_frame(direction, payload):
            if len(rec["frames"]) >= args.max_ws_frames:
                return
            if isinstance(payload, (bytes, bytearray)):
                rec["frames"].append({"dir": direction, "binary": True,
                                      "b64": base64.b64encode(bytes(payload)).decode()[:4000]})
            else:
                txt, _ = clip(redact_text(payload, redact))
                rec["frames"].append({"dir": direction, "binary": False, "text": txt})

        ws.on("framesent", lambda p: add_frame("sent", p))
        ws.on("framereceived", lambda p: add_frame("received", p))

    with sync_playwright() as p:
        kwargs = dict(user_data_dir=args.profile, headless=args.headless)
        if args.channel:
            kwargs["channel"] = args.channel
        ctx = p.chromium.launch_persistent_context(**kwargs)
        ctx.on("response", on_response)
        ctx.on("websocket", on_ws)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()

        target = args.notebook_url or "https://www.kaggle.com/account/login?returnUrl=/code/new"
        print("\n" + "=" * 65)
        print("Recording. Sign in if prompted, then perform the flows you want schemas for")
        print("(start session, pick accelerator, Add Data, stop session, ...).")
        print("Press Enter here when done.")
        print("=" * 65 + "\n")
        try:
            page.goto(target, wait_until="domcontentloaded", timeout=60000)
        except Exception as e:
            print(f"  [goto warning] {e}")

        stop = threading.Event()
        threading.Thread(target=lambda: (input(">>> Enter when done...\n"), stop.set()),
                         daemon=True).start()
        try:
            while not stop.is_set():
                if not ctx.pages or all(pg.is_closed() for pg in ctx.pages):
                    print("\nBrowser closed.")
                    break
                try:
                    page.wait_for_timeout(250)  # pump CDP events
                except Exception:
                    break
        except KeyboardInterrupt:
            print("\nInterrupted.")
        finally:
            try:
                time.sleep(1.0)
                ctx.close()
            except Exception:
                pass

    out_path.write_text(json.dumps(
        {"captured_at": time.time(), "filters": filters, "redacted": redact,
         "http": http_records, "websockets": ws_records}, indent=2))
    paths = {}
    for r in http_records:
        paths[r["path"]] = paths.get(r["path"], 0) + 1
    print(f"\nWrote {out_path}: {len(http_records)} HTTP, {len(ws_records)} ws")
    for path, n in sorted(paths.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>3}  {path}")
    if not redact:
        print("  WARNING: --no-redact — contains live secrets. Delete after use.")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="rnt-capture", description=__doc__)
    ap.add_argument("--notebook-url", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--channel", default=None, help='e.g. "chrome" if Google login blocks Chromium')
    ap.add_argument("--filter", action="append", help="URL substring to record (repeatable)")
    ap.add_argument("--include-v1", action="store_true")
    ap.add_argument("--max-ws-frames", type=int, default=40)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-redact", action="store_true")
    return ap


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
