"""Gentle background GPU relay probe for a Colab account (G4-only by default).

Never touches or interferes with an existing runtime. Probes at most 1 GPU every
`interval` seconds, stops immediately on HTTP 400 / 401 / 429 / auth / quota
errors, and exits with code 0 as soon as a target GPU is acquired or already
present on the account.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.database import Database
from backend.runtime import Runtime, TunnelRequestError

_FATAL_ERROR_MARKERS = (
    'invalid_grant',
    'HTTP 400',
    '400 Bad Request',
    'Token has been expired or revoked',
    'unauthorized',
)


def _is_fatal_auth_error(exc: Exception) -> bool:
    if isinstance(exc, TunnelRequestError):
        if exc.kind in {'auth', 'rate_limit', 'quota'}:
            return True
        if exc.status_code in {400, 401, 403, 429}:
            return True
    msg = str(exc)
    return any(marker.lower() in msg.lower() for marker in _FATAL_ERROR_MARKERS)


async def probe_loop(
    account_id: str | None = None,
    targets: tuple[str, ...] = ('G4',),
    interval: float = 30.0,
    max_rounds: int = 1200,
):
    db = Database(ROOT / 'data' / 'studio.sqlite3')
    settings = db.get('settings', 'main') or {}
    aid = account_id or settings.get('active_colab_account') or 'default'
    rt = Runtime(lambda: db.get('settings', 'main') or {}, lambda e, p=None: None)
    target_set = {t.upper() for t in targets}

    print(
        f'[relay] Starting gentle GPU relay probe: account={aid}, '
        f'targets={list(targets)}, interval={interval}s, max_rounds={max_rounds}',
        flush=True,
    )

    for idx in range(max_rounds):
        # 1. Check existing assignments first — never double-allocate target GPUs.
        try:
            live = await rt._list_assignments(account_id=aid)
        except Exception as exc:
            print(f'[relay] round={idx + 1} list_assignments error: {exc}', flush=True)
            if _is_fatal_auth_error(exc):
                print('[relay] Stopping immediately due to auth/HTTP 400/quota error.', flush=True)
                return 2
            await asyncio.sleep(interval)
            continue

        for row in live:
            if not isinstance(row, dict):
                continue
            accel = str(row.get('accelerator') or '').strip().upper()
            ep = str(row.get('endpoint') or '').strip()
            if accel in target_set and ep:
                print(
                    f'RELAY_ACQUIRED: {json.dumps({"accelerator": accel, "endpoint": ep, "account_id": aid}, ensure_ascii=False)}',
                    flush=True,
                )
                return 0

        gpu = targets[idx % len(targets)]
        req_id = str(uuid.uuid4())
        params = {
            'nbh': req_id.replace('-', '_').ljust(44, '.'),
            'variant': 'GPU',
            'accelerator': gpu,
        }
        ts = time.strftime('%H:%M:%S')
        try:
            first = await rt._tun_call('GET', '/tun/m/assign', params, account_id=aid)
            if isinstance(first, dict) and first.get('endpoint'):
                assigned = first
            elif isinstance(first, dict) and first.get('token'):
                assigned = await rt._tun_call(
                    'POST',
                    '/tun/m/assign',
                    params,
                    {'X-Goog-Colab-Token': first['token']},
                    account_id=aid,
                )
            else:
                print(f'[relay] {ts} round={idx + 1} {gpu} no token', flush=True)
                assigned = None

            if isinstance(assigned, dict) and assigned.get('endpoint'):
                ep = assigned['endpoint']
                accel = str(assigned.get('accelerator') or gpu).upper()
                print(
                    f'RELAY_ACQUIRED: {json.dumps({"accelerator": accel, "endpoint": ep, "account_id": aid}, ensure_ascii=False)}',
                    flush=True,
                )
                return 0
        except TunnelRequestError as exc:
            print(f'[relay] {ts} round={idx + 1} {gpu} -> {exc.kind} ({exc.status_code})', flush=True)
            if _is_fatal_auth_error(exc):
                print(f'[relay] Stopping to protect account ({exc.kind}, status={exc.status_code}).', flush=True)
                return 2
        except Exception as exc:
            print(f'[relay] {ts} round={idx + 1} {gpu} err: {exc}', flush=True)
            if _is_fatal_auth_error(exc):
                print('[relay] Stopping immediately due to auth/HTTP 400 error.', flush=True)
                return 2

        sleep_s = interval + random.uniform(0.0, 15.0)
        await asyncio.sleep(sleep_s)

    print('[relay] Reached max_rounds without acquiring target GPU.', flush=True)
    return 1


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Gentle Colab GPU relay probe')
    parser.add_argument('--account', default=None, help='Colab account slot ID (default: active_colab_account)')
    parser.add_argument('--targets', default='G4', help='Comma-separated GPU targets, e.g. G4 or G4,H100')
    parser.add_argument('--interval', type=float, default=30.0, help='Base polling interval in seconds')
    parser.add_argument('--max-rounds', type=int, default=1200, help='Maximum probe rounds')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = _parse_args()
    targets = tuple(t.strip().upper() for t in args.targets.split(',') if t.strip()) or ('G4',)
    raise SystemExit(
        asyncio.run(
            probe_loop(
                account_id=args.account,
                targets=targets,
                interval=args.interval,
                max_rounds=args.max_rounds,
            )
        )
    )
