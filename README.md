# GPUnited

A distributed compute fabric that turns heterogeneous GPUs and CPUs into a seamless unified compute resource. Donate your idle GPU, rent compute by the TFLOP.

## What it does

GPUnited pools GPUs and CPUs from anyone — gamers, researchers, cloud VMs — into a single compute fabric. Users pay only for actual TFLOPS consumed, not fixed GPU rentals.

```
You see:    "I need 50 TFLOPS for 2 hours"  →  $4.00
Not:        "I want 2x A100 for 4 hours"    →  $12.80
```

## Architecture

```
┌──────────────────────────────────────────┐
│            User / Client                  │
│  fabric infer --prompt "Hello world"      │
└──────────────────┬───────────────────────┘
                   │
┌──────────────────▼───────────────────────┐
│            Orchestrator                   │
│  Discovery, scheduling, failover,         │
│  pipeline planning, metering, billing     │
└──────────────────┬───────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    ▼              ▼              ▼
┌────────┐  ┌────────┐  ┌────────┐
│ GPU A  │  │ GPU B  │  │ CPU C  │
│ 4090   │→ │ 3060   │→ │ 32-cor │
│ 83 TF  │  │ 13 TF  │  │ 3 TF   │
│ Ly 0-34│  │ Ly35-74│  │ Ly75-79│
└────────┘  └────────┘  └────────┘
   Pipeline: activations flow via HTTP
```

## Key features

- **Unified compute** — GPUs and CPUs measured in TFLOPS, not device types
- **Proportional scheduling** — fast GPU gets 35 layers, slow CPU gets 1 layer, both finish in ~15ms
- **Fault tolerance** — unit drops off, pipeline auto-repairs from persistent storage
- **Pay-per-TFLOP** — metered billing by actual compute consumed
- **Model sharding** — auto-splits models across units by memory and TFLOPS
- **Zero config** — `fabric start` launches everything

## Quick start

```bash
# Start a local 3-stage fabric and run inference
python fabric.py start --stages 3 --prompt "Hello world"

# Or start components separately:
python fabric.py orchestrator --port 8080
python fabric.py unit --port 50051 --orchestrator http://localhost:8080
python fabric.py unit --port 50052 --device cpu --orchestrator http://localhost:8080
python fabric.py infer --prompt "What is 2+2?"

# Check status
python fabric.py status
```

## Components

| File | What it does |
|------|-------------|
| `orchestrator.py` | Scheduling, pipeline planning, failover, metering, billing |
| `compute_unit.py` | GPU/CPU agent — loads layers, runs inference, reports metrics |
| `model_storage.py` | Persistent model storage — sharding, caching, recovery |
| `fabric.py` | Unified CLI — start/stop/infer/status |

## How scheduling works

The orchestrator assigns model layers proportional to each unit's TFLOPS:

```
Unit         TFLOPS    Layers (70B model, 80 layers)
RTX 4090     83        35 layers  →  14.8ms/token
RTX 3060     13         5 layers  →  13.5ms/token
CPU (32-core) 3         1 layer   →  11.7ms/token
```

Each unit finishes in roughly the same time. No bottleneck from mixing hardware.

## How fault tolerance works

Model weights live in persistent storage (local disk / S3 / IPFS). Compute units are stateless caches:

1. Unit loads its shard from storage into memory
2. Unit processes inference requests
3. Unit goes offline → orchestrator detects missing heartbeat
4. Orchestrator finds replacement unit
5. Replacement downloads shard from storage (~2-5 seconds)
6. Pipeline resumes

No weights lost. No retraining. Just reload.

## How billing works

```
Every 100ms, each unit reports TFLOPS delivered.
Provider earns: $0.03/TFLOP-hour (75% of user price)
User pays:      $0.04/TFLOP-hour (spot) to $0.12 (priority)
Platform margin: 25%

Only actual compute is billed. Idle time = $0.
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- FastAPI + uvicorn
- aiohttp

```bash
pip install torch fastapi uvicorn aiohttp
```

## Roadmap

- [x] Orchestrator with TFLOPS-proportional scheduling
- [x] Compute unit agent (GPU + CPU)
- [x] Pipeline inference with HTTP tensor transport
- [x] Model sharding and persistent storage
- [x] Fault detection and pipeline repair
- [x] Metered billing
- [ ] HuggingFace model loading
- [ ] LoRA fine-tuning support
- [ ] Full pipeline training (forward + backward)
- [ ] Cross-machine networking
- [ ] Crypto settlement layer (USDC/staking)
- [ ] Provider reputation system
- [ ] Web dashboard

## License

MIT
