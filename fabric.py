"""
Compute Fabric — Unified Entry Point
======================================
One command to start the entire distributed compute fabric:
  orchestrator + compute units + client.

Usage:
    # Start a local fabric with 3 stages (simulates distributed)
    python fabric.py start --stages 3

    # Start a local fabric and run inference
    python fabric.py start --stages 3 --prompt "Hello world"

    # Start just the orchestrator
    python fabric.py orchestrator --port 8080

    # Start just a compute unit
    python fabric.py unit --port 50051 --orchestrator http://localhost:8080

    # Send a prompt to a running fabric
    python fabric.py infer --prompt "What is 2+2?"

    # Check fabric status
    python fabric.py status
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional

# Ensure we can import siblings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_ORCH_PORT = 8080
DEFAULT_UNIT_BASE_PORT = 50051
D_MODEL = 256
N_LAYERS = 8
VOCAB_SIZE = 1000


# ---------------------------------------------------------------------------
# Orchestrator server (wraps orchestrator.py with HTTP API)
# ---------------------------------------------------------------------------

def start_orchestrator_server(port: int):
    """Start the orchestrator as a FastAPI server."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from orchestrator import (
        Orchestrator, ComputeUnit, DeviceType, UnitStatus, MODEL_REGISTRY, ModelSpec
    )
    import uvicorn

    # Register our demo model
    MODEL_REGISTRY["demo-model"] = ModelSpec(
        "demo-model", N_LAYERS, D_MODEL, 8, 0.01, 0.5, 0.001
    )

    orch = Orchestrator()
    app = FastAPI(title="Compute Fabric Orchestrator")

    @app.get("/status")
    async def status():
        return orch.status()

    @app.post("/register")
    async def register(data: dict):
        unit = ComputeUnit(
            unit_id=data["unit_id"],
            device_type=DeviceType(data["device_type"]),
            tflops=data["tflops"],
            memory_gb=data["memory_gb"],
            address=data["address"],
            region=data.get("region", "local"),
        )
        orch.register_unit(unit)
        return {"status": "registered", "unit_id": unit.unit_id}

    @app.post("/heartbeat")
    async def heartbeat(data: dict):
        return orch.heartbeat(
            data["unit_id"],
            utilization=data.get("utilization", 0),
            tflops_delivered=data.get("tflops_delivered", 0),
            memory_used_gb=data.get("memory_used_gb", 0),
        )

    @app.post("/deregister")
    async def deregister(data: dict):
        orch.deregister_unit(data["unit_id"])
        return {"status": "deregistered"}

    @app.post("/create_pipeline")
    async def create_pipeline(data: dict):
        pipeline = orch.create_pipeline(
            data["model_name"], data.get("priority", "balanced"))
        if pipeline:
            stages = []
            for s in pipeline.stages:
                unit = orch.units[s.unit_id]
                stages.append({
                    "unit_id": s.unit_id,
                    "address": unit.address,
                    "layer_start": s.layer_start,
                    "layer_end": s.layer_end,
                    "tflops": s.tflops,
                    "est_ms": s.est_time_per_token_ms,
                })
            return {
                "pipeline_id": pipeline.pipeline_id,
                "stages": stages,
                "total_tflops": pipeline.total_tflops,
            }
        return {"error": "could not create pipeline"}

    @app.post("/update_latency")
    async def update_latency(data: dict):
        orch.update_latency(data["unit_id"], data["latencies"])
        return {"status": "ok"}

    @app.get("/health")
    async def health():
        return orch.health_check()

    @app.get("/pricing")
    async def pricing():
        return {
            "per_tflop_hour": orch.pricing.price_per_tflop_hour(),
            "demand_multiplier": orch.pricing.demand_multiplier,
        }

    @app.get("/metering")
    async def metering():
        return orch.metering.summary()

    print(f"[orchestrator] Starting on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


# ---------------------------------------------------------------------------
# Compute unit with auto-registration
# ---------------------------------------------------------------------------

def start_unit_server(port: int, device: str, orchestrator_url: str):
    """Start a compute unit that auto-registers with the orchestrator."""
    import aiohttp
    from compute_unit import ComputeUnitServer, create_app, benchmark_tflops, get_memory_gb
    import uvicorn

    unit = ComputeUnitServer(port, device, orchestrator_url)
    unit.benchmark()

    # Register with orchestrator
    import requests
    try:
        resp = requests.post(f"{orchestrator_url}/register", json={
            "unit_id": unit.unit_id,
            "device_type": unit.device,
            "tflops": unit.tflops,
            "memory_gb": unit.memory_gb,
            "address": f"http://localhost:{port}",
            "region": "local",
        }, timeout=5)
        if resp.ok:
            print(f"[unit {unit.unit_id}] Registered with orchestrator "
                  f"({unit.tflops:.1f} TFLOPS, {unit.memory_gb:.1f}GB)", flush=True)
        else:
            print(f"[unit {unit.unit_id}] Failed to register: {resp.text}", flush=True)
    except Exception as e:
        print(f"[unit {unit.unit_id}] Could not reach orchestrator: {e}", flush=True)

    app = create_app(unit)
    print(f"[unit {unit.unit_id}] Serving on port {port} ({unit.device})", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


# ---------------------------------------------------------------------------
# Pipeline setup — tell units what to load and who's next
# ---------------------------------------------------------------------------

async def setup_pipeline(orchestrator_url: str, model_name: str = "demo-model"):
    """Create a pipeline via the orchestrator and configure all units."""
    import aiohttp

    async with aiohttp.ClientSession() as session:
        # Create pipeline
        async with session.post(f"{orchestrator_url}/create_pipeline",
                                json={"model_name": model_name}) as resp:
            pipeline = await resp.json()

        if "error" in pipeline:
            print(f"[fabric] Pipeline creation failed: {pipeline['error']}", flush=True)
            return None

        stages = pipeline["stages"]
        print(f"[fabric] Pipeline {pipeline['pipeline_id']}: "
              f"{len(stages)} stages, {pipeline['total_tflops']:.1f} TFLOPS", flush=True)

        # Tell each unit to load its layers
        for i, stage in enumerate(stages):
            next_url = stages[i + 1]["address"] if i < len(stages) - 1 else None
            config = {
                "model_name": model_name,
                "layer_start": stage["layer_start"],
                "layer_end": stage["layer_end"],
                "n_total_layers": N_LAYERS,
                "d_model": D_MODEL,
                "vocab_size": VOCAB_SIZE,
            }
            if next_url:
                config["next_stage_url"] = next_url

            async with session.post(f"{stage['address']}/load", json=config) as resp:
                result = await resp.json()
                role = ""
                if stage["layer_start"] == 0:
                    role = " [FIRST]"
                if stage["layer_end"] == N_LAYERS:
                    role = " [LAST]"
                print(f"  Stage {i}: {stage['unit_id']} → "
                      f"layers {stage['layer_start']}-{stage['layer_end']-1} "
                      f"({stage['tflops']:.1f} TFLOPS, ~{stage['est_ms']:.1f}ms){role}",
                      flush=True)

        return pipeline


# ---------------------------------------------------------------------------
# Inference client
# ---------------------------------------------------------------------------

async def run_inference(first_stage_url: str, prompt_tokens: List[int],
                        n_tokens: int = 10):
    """Send tokens through the pipeline and generate output."""
    import aiohttp

    print(f"\n[fabric] Generating {n_tokens} tokens...", flush=True)

    generated = []
    current_tokens = prompt_tokens

    async with aiohttp.ClientSession() as session:
        for step in range(n_tokens):
            t0 = time.time()
            headers = {
                "X-Request-ID": f"gen-{step:04d}",
                "X-Input-Type": "tokens",
            }
            async with session.post(
                f"{first_stage_url}/forward",
                json={"token_ids": [current_tokens]},
                headers=headers,
            ) as resp:
                result = await resp.json()

            elapsed_ms = (time.time() - t0) * 1000
            token = result.get("token", 0)
            generated.append(token)
            current_tokens = current_tokens + [token]

            if step < 3 or step == n_tokens - 1:
                print(f"  Step {step+1}: token={token}, {elapsed_ms:.1f}ms", flush=True)
            elif step == 3:
                print(f"  ...", flush=True)

    total_ms = sum(1 for _ in generated)  # placeholder
    print(f"\n  Generated {len(generated)} tokens: {generated}", flush=True)
    return generated


# ---------------------------------------------------------------------------
# Full fabric start — orchestrator + units + pipeline + inference
# ---------------------------------------------------------------------------

def start_fabric(n_stages: int = 3, prompt: Optional[str] = None,
                 n_tokens: int = 10):
    """Start the entire fabric: orchestrator + compute units + pipeline."""

    print("=" * 60, flush=True)
    print("  COMPUTE FABRIC — STARTING", flush=True)
    print("=" * 60, flush=True)

    orch_port = DEFAULT_ORCH_PORT
    orch_url = f"http://localhost:{orch_port}"
    processes = []

    def cleanup(sig=None, frame=None):
        print("\n[fabric] Shutting down...", flush=True)
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait(timeout=5)
        print("[fabric] All processes stopped.", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    try:
        # Start orchestrator
        print(f"\n[fabric] Starting orchestrator on port {orch_port}...", flush=True)
        p_orch = subprocess.Popen(
            [sys.executable, __file__, "orchestrator", "--port", str(orch_port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        processes.append(p_orch)
        time.sleep(2)  # wait for server to start

        # Start compute units
        unit_ports = []
        for i in range(n_stages):
            port = DEFAULT_UNIT_BASE_PORT + i
            unit_ports.append(port)
            # Alternate devices for testing: first units get MPS/CUDA, last gets CPU
            device = "cpu" if i == n_stages - 1 and n_stages > 1 else "auto"
            print(f"[fabric] Starting compute unit {i} on port {port} ({device})...",
                  flush=True)
            p_unit = subprocess.Popen(
                [sys.executable, __file__, "unit",
                 "--port", str(port),
                 "--device", device,
                 "--orchestrator", orch_url],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            processes.append(p_unit)

        # Wait for units to register
        print("[fabric] Waiting for units to register...", flush=True)
        time.sleep(5)

        # Check status
        import requests
        try:
            resp = requests.get(f"{orch_url}/status", timeout=5)
            status = resp.json()
            n_online = status["units"]["online"]
            total_tflops = status["tflops"]["total"]
            print(f"\n[fabric] {n_online} units online, {total_tflops:.1f} total TFLOPS",
                  flush=True)

            if status["units"].get("by_type"):
                for dtype, count in status["units"]["by_type"].items():
                    tflops = status["tflops"]["by_type"].get(dtype, 0)
                    print(f"  {dtype}: {count} units, {tflops:.1f} TFLOPS", flush=True)
        except Exception as e:
            print(f"[fabric] Could not get status: {e}", flush=True)

        # Setup pipeline
        print(f"\n[fabric] Creating pipeline for demo-model...", flush=True)
        pipeline = asyncio.run(setup_pipeline(orch_url, "demo-model"))

        if pipeline and prompt:
            # Run inference
            first_stage_url = pipeline["stages"][0]["address"]
            # Convert prompt to token IDs (dummy tokenization: char codes)
            tokens = [ord(c) % VOCAB_SIZE for c in prompt]
            asyncio.run(run_inference(first_stage_url, tokens, n_tokens))

        if not prompt:
            # Keep running
            print(f"\n[fabric] Fabric is running. Send requests to {orch_url}", flush=True)
            print(f"[fabric] Press Ctrl+C to stop.\n", flush=True)

            # Print status every 10 seconds
            while True:
                time.sleep(10)
                try:
                    resp = requests.get(f"{orch_url}/health", timeout=5)
                    h = resp.json()
                    print(f"[fabric] {h['units_online']} units, "
                          f"{h['total_tflops']:.1f} TFLOPS, "
                          f"${h['price_per_tflop_hr']:.4f}/TFLOP-hr", flush=True)
                except Exception:
                    pass

    except Exception as e:
        print(f"[fabric] Error: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        if prompt:  # auto-stop after inference
            cleanup()


# ---------------------------------------------------------------------------
# Status check
# ---------------------------------------------------------------------------

def check_status(orch_url: str = f"http://localhost:{DEFAULT_ORCH_PORT}"):
    import requests
    try:
        resp = requests.get(f"{orch_url}/status", timeout=5)
        s = resp.json()
        print(f"\n{'='*60}")
        print(f"  COMPUTE FABRIC STATUS")
        print(f"{'='*60}")
        print(f"  Units: {s['units']['online']}/{s['units']['total']} online")
        for dtype, count in s['units'].get('by_type', {}).items():
            tflops = s['tflops']['by_type'].get(dtype, 0)
            print(f"    {dtype}: {count} units, {tflops:.1f} TFLOPS")
        print(f"  Total TFLOPS: {s['tflops']['total']:.1f}")
        print(f"  Pipelines: {s['pipelines']['active']} active")
        print(f"  Price: ${s['pricing']['per_tflop_hour']:.4f}/TFLOP-hr")
        if s['metering']['total_tflop_hours'] > 0:
            print(f"  Delivered: {s['metering']['total_tflop_hours']:.2f} TFLOP-hrs")
        print(f"{'='*60}\n")
    except Exception as e:
        print(f"Cannot reach orchestrator at {orch_url}: {e}")


# ---------------------------------------------------------------------------
# Main — unified CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute Fabric")
    subparsers = parser.add_subparsers(dest="command", help="Command")

    # fabric start
    p_start = subparsers.add_parser("start", help="Start the full fabric")
    p_start.add_argument("--stages", type=int, default=3, help="Number of compute units")
    p_start.add_argument("--prompt", type=str, default=None, help="Run inference with this prompt")
    p_start.add_argument("--tokens", type=int, default=10, help="Tokens to generate")

    # fabric orchestrator
    p_orch = subparsers.add_parser("orchestrator", help="Start orchestrator only")
    p_orch.add_argument("--port", type=int, default=DEFAULT_ORCH_PORT)

    # fabric unit
    p_unit = subparsers.add_parser("unit", help="Start a compute unit")
    p_unit.add_argument("--port", type=int, default=DEFAULT_UNIT_BASE_PORT)
    p_unit.add_argument("--device", type=str, default="auto")
    p_unit.add_argument("--orchestrator", type=str, default=f"http://localhost:{DEFAULT_ORCH_PORT}")

    # fabric infer
    p_infer = subparsers.add_parser("infer", help="Run inference")
    p_infer.add_argument("--prompt", type=str, required=True)
    p_infer.add_argument("--tokens", type=int, default=10)

    # fabric status
    subparsers.add_parser("status", help="Check fabric status")

    args = parser.parse_args()

    if args.command == "start":
        start_fabric(args.stages, args.prompt, args.tokens)
    elif args.command == "orchestrator":
        start_orchestrator_server(args.port)
    elif args.command == "unit":
        start_unit_server(args.port, args.device, args.orchestrator)
    elif args.command == "infer":
        first_url = f"http://localhost:{DEFAULT_UNIT_BASE_PORT}"
        tokens = [ord(c) % VOCAB_SIZE for c in args.prompt]
        asyncio.run(run_inference(first_url, tokens, args.tokens))
    elif args.command == "status":
        check_status()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
