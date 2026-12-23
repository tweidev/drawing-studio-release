# Drawing Studio Ops Scripts

Helper scripts for Colab GPU probing, handoff, and telemetry monitoring. All scripts resolve the repository root automatically and read credentials from local `data/` and `config/private/` (never commit those directories).

## 1. `relay_gpu_probe.py` — Gentle G4-only GPU Probe

Polls Colab for target GPU(s) without falling back to lower-tier cards (e.g. T4/L4). Stops immediately on HTTP 400 / 401 / 403 / 429, OAuth `invalid_grant`, or quota errors.

```bash
python ops/relay_gpu_probe.py --account account3 --targets G4 --interval 30 --max-rounds 1200
```

## 2. `run_24h_g4_relay.py` — 24h G4 Probe + Automatic Handoff

Clears any stale web allocation, runs `relay_gpu_probe.py` for G4-only, hands off the acquired runtime to Drawing Studio (`/api/runtime/start`), and waits for ComfyUI readiness. Pass `--retry-failed` to resubmit tasks interrupted by a recent Colab disconnect.

```bash
python ops/run_24h_g4_relay.py --account account3 --interval 30 --max-rounds 2880
```

## 3. `monitor_g4_gpu.py` — 1s GPU Telemetry Monitor

Attaches a temporary Jupyter kernel to the active Drawing Studio runtime, samples `nvidia-smi` every second in batches, correlates with active tasks, and prints a load summary (GPU util, memory bandwidth, VRAM, power, temperature, SM clocks).

```bash
python ops/monitor_g4_gpu.py 600
```
