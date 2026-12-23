"""Real-time 1-second GPU telemetry monitor for an active Drawing Studio runtime.

Spawns an isolated temporary Jupyter kernel on the active Colab runtime, samples
`nvidia-smi` at 1s intervals in batches, correlates with active Drawing Studio
tasks, and prints a summary table upon completion.
"""
from __future__ import annotations

import argparse
import asyncio
import http.cookiejar
import json
import pathlib
import statistics
import sys
import time
import urllib.request
from urllib.parse import quote

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.database import Database
from backend.runtime import Runtime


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


def get_active_task_label(op, base_url: str) -> str:
    try:
        data = json.loads(
            op.open(f'{base_url}/api/tasks?page=1&limit=10&paginated=true&status=active', timeout=5).read().decode()
        )
        items = data.get('items') or []
        running = [t for t in items if t.get('status') == 'running']
        if running:
            parts = []
            for t in sorted(running, key=lambda x: int(x.get('worker_port') or 8188)):
                p = str(t.get('worker_port') or '?')[-2:]
                st = (t.get('stage') or 'run')[:3]
                wf = (t.get('params') or {}).get('workflow_id') or '?'
                short_wf = wf.split('-')[0]
                parts.append(f'{p}:{st}({short_wf})')
            return f'{len(running)}run[' + ','.join(parts) + ']'
        return f'idle(queued={len(items)})'
    except Exception:
        return '?'


def make_batch_code(n_samples: int) -> str:
    return (
        'import subprocess, time\n'
        f'for _i in range({n_samples}):\n'
        '  _t0 = time.monotonic()\n'
        "  _ts = time.strftime('%H:%M:%S', time.gmtime(time.time() + 8*3600))\n"
        '  _out = subprocess.getoutput('
        "'nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,"
        "power.draw,power.limit,temperature.gpu,clocks.current.sm --format=csv,noheader,nounits').strip()\n"
        "  print('SMI:' + _ts + '|' + _out)\n"
        f'  if _i < {n_samples - 1}:\n'
        '    _sl = 1.0 - (time.monotonic() - _t0)\n'
        '    if _sl > 0: time.sleep(_sl)\n'
    )


async def main(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip('/')
    pw_path = ROOT / 'data' / 'admin-password'
    duration_sec = args.duration
    batch_seconds = args.batch_seconds

    op = make_opener(base_url, pw_path)
    rt_info = json.loads(op.open(f'{base_url}/api/runtime', timeout=10).read().decode())
    if rt_info.get('state') != 'ready':
        print(f"[monitor] Runtime not ready: state={rt_info.get('state')}", flush=True)
        return 1

    db = Database(ROOT / 'data' / 'studio.sqlite3')
    rt = Runtime(lambda: db.get('settings', 'main') or {}, lambda e, p=None: None)
    rt._save = lambda **kw: None
    rt.handle.update({
        'endpoint': rt_info['endpoint'],
        'colab_account': rt_info.get('colab_account') or 'default',
        'state': 'ready',
    })

    url, token = await rt._connection()
    params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
    headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(url + '/api/kernels', json={'name': 'python3'}, params=params, headers=headers)
        r.raise_for_status()
        kernel_id = r.json()['id']

    rt.handle['kernel_id'] = kernel_id

    print(
        f"[monitor] Started {duration_sec}s GPU monitor | GPU={rt_info.get('actual_gpu')} | "
        f"endpoint={rt_info.get('endpoint')} | interval=1s (batched {batch_seconds}s) | temp_kernel={kernel_id[:8]}",
        flush=True,
    )
    print(
        f"{'Time':>8s} | {'GPU%':>5s} | {'MemBW%':>6s} | {'VRAM (GiB)':>14s} | {'Power (W)':>13s} | {'Temp':>4s} | {'SM MHz':>6s} | Active Task",
        flush=True,
    )
    print('-' * 105, flush=True)

    samples = []
    start_t = time.monotonic()
    end_t = start_t + duration_sec
    errors = 0

    try:
        while True:
            remaining = end_t - time.monotonic()
            if remaining <= 0.5:
                break
            n_cur = min(batch_seconds, max(1, int(round(remaining))))
            task_lbl = get_active_task_label(op, base_url)
            try:
                res = await rt.execute(make_batch_code(n_cur), timeout=n_cur + 25, activity=False, interrupt_on_timeout=False)
                stdout = res.get('stdout') or ''
                got = 0
                for raw_line in stdout.splitlines():
                    if not raw_line.startswith('SMI:'):
                        continue
                    body = raw_line[4:].strip()
                    if '|' not in body:
                        continue
                    ts, csv_part = body.split('|', 1)
                    parts = [p.strip() for p in csv_part.split(',')]
                    if len(parts) < 8:
                        continue
                    gpu_u = float(parts[0])
                    mem_u = float(parts[1])
                    vram_used = float(parts[2]) / 1024.0
                    vram_tot = float(parts[3]) / 1024.0
                    pwr = float(parts[4])
                    pwr_lim = float(parts[5])
                    temp = float(parts[6])
                    sm_clk = float(parts[7])
                    samples.append({
                        'ts': ts,
                        'gpu': gpu_u,
                        'membw': mem_u,
                        'vram': vram_used,
                        'vram_tot': vram_tot,
                        'pwr': pwr,
                        'pwr_lim': pwr_lim,
                        'temp': temp,
                        'sm': sm_clk,
                        'task': task_lbl,
                    })
                    got += 1
                    print(
                        f'{ts:>8s} | {gpu_u:4.0f}% | {mem_u:5.0f}% | {vram_used:5.1f}/{vram_tot:5.1f}G | '
                        f'{pwr:5.0f}/{pwr_lim:4.0f}W | {temp:3.0f}C | {sm_clk:6.0f} | {task_lbl}',
                        flush=True,
                    )
                if got == 0:
                    errors += 1
                    print(f"{time.strftime('%H:%M:%S'):>8s} | empty batch: {stdout!r}", flush=True)
            except Exception as exc:
                errors += 1
                print(f"{time.strftime('%H:%M:%S'):>8s} | batch error: {type(exc).__name__}: {exc}", flush=True)
                await asyncio.sleep(2.0)
    finally:
        try:
            url, token = await rt._connection()
            params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
            headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
            async with httpx.AsyncClient(timeout=15) as client:
                await client.delete(url + '/api/kernels/' + quote(kernel_id, safe=''), params=params, headers=headers)
            print(f'\n[monitor] Cleaned up temp kernel {kernel_id[:8]}.', flush=True)
        except Exception as exc:
            print(f'\n[monitor] Cleanup note: {exc}', flush=True)

    if not samples:
        print('[monitor] No valid samples collected.', flush=True)
        return 1

    gpus = [s['gpu'] for s in samples]
    membws = [s['membw'] for s in samples]
    vrams = [s['vram'] for s in samples]
    pwrs = [s['pwr'] for s in samples]
    temps = [s['temp'] for s in samples]
    sms = [s['sm'] for s in samples]
    n = len(samples)
    high_pct = 100.0 * sum(1 for x in gpus if x >= 80) / n
    mid_pct = 100.0 * sum(1 for x in gpus if 10 <= x < 80) / n
    idle_pct = 100.0 * sum(1 for x in gpus if x < 10) / n

    wf_buckets = {}
    for s in samples:
        t = s['task']
        wf = t.split('(')[1].rstrip(')') if '(' in t else t
        wf_buckets.setdefault(wf, []).append(s)

    print(f'\n=== {duration_sec}s (1s) GPU LOAD SUMMARY ===', flush=True)
    print(f'Samples: {n} valid (1s interval), {errors} batch errors (duration={time.monotonic() - start_t:.1f}s)', flush=True)
    print(f'GPU Util:   avg={statistics.mean(gpus):.1f}%  median={statistics.median(gpus):.1f}%  min={min(gpus):.0f}%  max={max(gpus):.0f}%', flush=True)
    print(f'Load Split: high(>=80%)={high_pct:.1f}%  mid(10-79%)={mid_pct:.1f}%  idle(<10%)={idle_pct:.1f}%', flush=True)
    print(f'Mem BW%:    avg={statistics.mean(membws):.1f}%  max={max(membws):.0f}%', flush=True)
    print(f"VRAM Used:  avg={statistics.mean(vrams):.1f} GiB  min={min(vrams):.1f} GiB  max={max(vrams):.1f} GiB / {samples[0]['vram_tot']:.1f} GiB", flush=True)
    print(f"Power Draw: avg={statistics.mean(pwrs):.1f} W  max={max(pwrs):.1f} W / {samples[0]['pwr_lim']:.0f} W", flush=True)
    print(f'Temp / SM:  avg={statistics.mean(temps):.1f} C (max {max(temps):.0f} C) | SM avg={statistics.mean(sms):.0f} MHz (max {max(sms):.0f} MHz)', flush=True)
    print('\nBy Workflow / State:', flush=True)
    for wf, arr in wf_buckets.items():
        g = [x['gpu'] for x in arr]
        v = [x['vram'] for x in arr]
        p = [x['pwr'] for x in arr]
        idle_w = 100.0 * sum(1 for x in g if x < 10) / len(g)
        print(f'  - {wf:30s}: n={len(arr):3d}s | GPU avg={statistics.mean(g):5.1f}% (idle<10%: {idle_w:4.1f}%) | VRAM max={max(v):4.1f}G | Power avg={statistics.mean(p):5.1f}W', flush=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='1s GPU telemetry monitor for Drawing Studio')
    parser.add_argument('duration', nargs='?', type=int, default=600, help='Monitoring duration in seconds (default: 600)')
    parser.add_argument('--batch-seconds', type=int, default=10, help='Samples per Jupyter batch (default: 10)')
    parser.add_argument('--base-url', default='http://127.0.0.1:7860', help='Drawing Studio base URL')
    return parser.parse_args(argv)


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main(_parse_args())))
