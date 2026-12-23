"""Long-running G4-only relay probe with automatic Drawing Studio handoff.

Polls Colab for a G4 GPU via `ops.relay_gpu_probe.probe_loop`, hands the
acquired runtime over to Drawing Studio (`/api/runtime/start`), waits for
ComfyUI to become ready, and optionally resubmits recently interrupted tasks.
"""
from __future__ import annotations

import argparse
import asyncio
import http.cookiejar
import json
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.database import Database
from ops.relay_gpu_probe import probe_loop


def make_opener(base_url: str, pw_path: pathlib.Path):
    pw = pw_path.read_text(encoding='utf-8').strip()
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.open(
        urllib.request.Request(
            f'{base_url}/api/auth/login',
            data=json.dumps({'password': pw}).encode(),
            headers={'Content-Type': 'application/json'},
        ),
        timeout=5,
    )
    return op


def _resolve_account(account: str | None) -> str:
    if account:
        return account
    db = Database(ROOT / 'data' / 'studio.sqlite3')
    settings = db.get('settings', 'main') or {}
    return str(settings.get('active_colab_account') or 'default')


async def main(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip('/')
    pw_path = ROOT / 'data' / 'admin-password'
    account_id = _resolve_account(args.account)

    # Stop any stale web allocation first so only relay_gpu_probe touches Colab.
    op = make_opener(base_url, pw_path)
    rt = json.loads(op.open(f'{base_url}/api/runtime', timeout=10).read().decode())
    if rt.get('state') in ('allocating', 'retrying', 'disconnected', 'error'):
        try:
            op.open(
                urllib.request.Request(
                    f'{base_url}/api/runtime/stop',
                    data=b'{}',
                    headers={'Content-Type': 'application/json'},
                ),
                timeout=15,
            )
            print('[g4-relay] Cleared web runtime state before starting relay probe.', flush=True)
        except Exception as exc:
            print('[g4-relay] Clear web runtime note:', exc, flush=True)

    rc = await probe_loop(
        account_id=account_id,
        targets=('G4',),
        interval=args.interval,
        max_rounds=args.max_rounds,
    )
    print(f'[g4-relay] probe_loop exited with rc={rc}', flush=True)
    if rc != 0:
        return rc

    # Hand off acquired G4 to Drawing Studio (takes over existing G4 assignment).
    op = make_opener(base_url, pw_path)
    payload = {
        'gpu': 'G4',
        'mode': 'temporary',
        'account_id': account_id,
        'gpu_strategy': 'single',
        'auto_retry': False,
    }
    r = op.open(
        urllib.request.Request(
            f'{base_url}/api/runtime/start',
            data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json'},
        ),
        timeout=15,
    )
    print('[g4-relay] HANDOFF TO DRAWING STUDIO:', r.status, r.read().decode()[:200], flush=True)

    # Wait until ComfyUI is ready.
    for i in range(120):
        time.sleep(5)
        rt = json.loads(op.open(f'{base_url}/api/runtime', timeout=10).read().decode())
        st = rt.get('state')
        if i % 6 == 0 or st in ('ready', 'error', 'disconnected', 'off'):
            print(f"[g4-relay] BOOTSTRAP [{i * 5}s] state={st} msg={rt.get('message')} err={rt.get('error')}", flush=True)
        if st == 'ready':
            print('[g4-relay] G4 READY! GPU:', rt.get('actual_gpu'), 'endpoint:', rt.get('endpoint'), flush=True)
            if not args.retry_failed:
                return 0
            retry_markers = (
                'Colab运行时已回收或释放',
                'GPU/ComfyUI 未就绪',
                'GPU 运行时连接中断',
                'GPU尚未申请',
                '服务重启中断了提交',
            )
            to_retry = []
            seen_keys = set()
            page = 1
            while page <= 20:
                items = json.loads(
                    op.open(f'{base_url}/api/tasks?page={page}&limit=100&paginated=true', timeout=15).read().decode()
                ).get('items', [])
                if not items:
                    break
                stop = False
                for t in items:
                    if t.get('status') == 'completed':
                        stop = True
                        break
                    err_txt = str(t.get('error') or '')
                    if t.get('status') == 'failed' and any(m in err_txt for m in retry_markers):
                        p_obj = t.get('params') or {}
                        dedup_key = (p_obj.get('workflow_id') or '', p_obj.get('prompt') or '')
                        if dedup_key not in seen_keys:
                            seen_keys.add(dedup_key)
                            to_retry.append(t)
                if stop:
                    break
                page += 1
            to_retry.reverse()
            print(f'[g4-relay] RETRYING {len(to_retry)} FAILED TASKS...', flush=True)
            ok = 0
            fail = 0
            for t in to_retry:
                p = dict(t.get('params') or {})
                p.pop('model_snapshot', None)
                try:
                    op.open(
                        urllib.request.Request(
                            f'{base_url}/api/tasks',
                            data=json.dumps(p).encode(),
                            headers={'Content-Type': 'application/json'},
                        ),
                        timeout=15,
                    )
                    ok += 1
                except Exception as exc:
                    fail += 1
                    print('[g4-relay] RETRY ERR:', t['id'][:8], exc, flush=True)
            print(f'[g4-relay] ALL DONE: ok={ok}, fail={fail}', flush=True)
            return 0
        if st in ('error', 'disconnected', 'off'):
            print('[g4-relay] Bootstrap failed:', rt.get('error'), flush=True)
            return 3
    return 4


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='24h G4-only relay probe with Drawing Studio handoff')
    parser.add_argument('--account', default=None, help='Colab account slot ID (default: active_colab_account)')
    parser.add_argument('--base-url', default='http://127.0.0.1:7860', help='Drawing Studio base URL')
    parser.add_argument('--interval', type=float, default=30.0, help='Base polling interval in seconds')
    parser.add_argument('--max-rounds', type=int, default=2880, help='Maximum probe rounds (~24h at 30s+jitter)')
    parser.add_argument('--retry-failed', action='store_true', help='Resubmit recently disconnected tasks after ready')
    return parser.parse_args(argv)


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main(_parse_args())))
