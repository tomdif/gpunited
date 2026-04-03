"""
Compute Unit Agent
==================
Runs on each provider's machine. Loads assigned model layers,
accepts activation tensors via HTTP, runs the forward pass,
sends output to the next stage in the pipeline.

Supports GPU (CUDA/MPS) and CPU inference seamlessly.

Usage:
    # Start a compute unit on port 50051
    python compute_unit.py --port 50051 --device mps --orchestrator http://localhost:8080

    # Or auto-detect device
    python compute_unit.py --port 50051 --orchestrator http://localhost:8080
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import math
import os
import struct
import time
import uuid
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("compute_unit")


# ---------------------------------------------------------------------------
# Simple transformer layer (for demo — replace with real model loading)
# ---------------------------------------------------------------------------

class DemoTransformerLayer(nn.Module):
    """A single transformer layer for testing the pipeline."""

    def __init__(self, d_model=512, n_heads=8, ff_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff_up = nn.Linear(d_model, d_model * ff_mult, bias=False)
        self.ff_down = nn.Linear(d_model * ff_mult, d_model, bias=False)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.q(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(out)
        x = x + self.ff_down(F.gelu(self.ff_up(self.ln2(x))))
        return x


class DemoModel:
    """A simple multi-layer transformer for pipeline testing."""

    def __init__(self, n_layers=8, d_model=512, n_heads=8, vocab_size=1000):
        self.n_layers = n_layers
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            DemoTransformerLayer(d_model, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)


# ---------------------------------------------------------------------------
# Tensor serialization (fast, no pickling)
# ---------------------------------------------------------------------------

def serialize_tensor(t: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes: header (shape + dtype) + raw data."""
    buf = io.BytesIO()
    # Header: ndim, shape, dtype string
    shape = t.shape
    dtype_str = str(t.dtype).encode()
    buf.write(struct.pack("I", len(shape)))
    for s in shape:
        buf.write(struct.pack("Q", s))
    buf.write(struct.pack("I", len(dtype_str)))
    buf.write(dtype_str)
    # Data
    data = t.contiguous().cpu().numpy().tobytes()
    buf.write(data)
    return buf.getvalue()


def deserialize_tensor(data: bytes, device: str = "cpu") -> torch.Tensor:
    """Deserialize bytes back to a tensor."""
    buf = io.BytesIO(data)
    ndim = struct.unpack("I", buf.read(4))[0]
    shape = tuple(struct.unpack("Q", buf.read(8))[0] for _ in range(ndim))
    dtype_len = struct.unpack("I", buf.read(4))[0]
    dtype_str = buf.read(dtype_len).decode()
    dtype = getattr(torch, dtype_str.replace("torch.", ""))
    raw = buf.read()
    import numpy as np
    arr = np.frombuffer(raw, dtype=np.float32 if "float32" in dtype_str else np.float16)
    t = torch.from_numpy(arr.copy()).reshape(shape)
    if "float16" in dtype_str:
        t = t.to(torch.float16)
    return t.to(device)


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def benchmark_tflops(device: str, duration_seconds: float = 2.0) -> float:
    """Measure actual TFLOPS by running matrix multiplications."""
    dev = torch.device(device)
    size = 1024
    dtype = torch.float32

    a = torch.randn(size, size, device=dev, dtype=dtype)
    b = torch.randn(size, size, device=dev, dtype=dtype)

    # Warmup
    for _ in range(5):
        _ = a @ b
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()

    flops_per_matmul = 2 * size ** 3
    count = 0
    t0 = time.time()
    while time.time() - t0 < duration_seconds:
        _ = a @ b
        count += 1

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.time() - t0
    tflops = (flops_per_matmul * count) / elapsed / 1e12
    return tflops


def get_memory_gb(device: str) -> float:
    """Get available memory in GB."""
    if device == "cuda":
        return torch.cuda.get_device_properties(0).total_mem / 1e9
    elif device == "mps":
        # Apple Silicon — estimate from system memory
        import subprocess
        result = subprocess.run(["sysctl", "hw.memsize"], capture_output=True, text=True)
        total = int(result.stdout.split(":")[1].strip()) / 1e9
        return total * 0.7  # ~70% available for ML
    else:
        import psutil
        return psutil.virtual_memory().available / 1e9 if hasattr(__builtins__, '__import__') else 8.0


# ---------------------------------------------------------------------------
# Compute Unit Server
# ---------------------------------------------------------------------------

class ComputeUnitServer:
    """The agent that runs on each provider machine."""

    def __init__(self, port: int, device: str = "auto",
                 orchestrator_url: str = "http://localhost:8080"):
        self.port = port
        self.orchestrator_url = orchestrator_url
        self.unit_id = f"unit-{uuid.uuid4().hex[:8]}"

        # Auto-detect device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.layers: nn.ModuleList = nn.ModuleList()
        self.layer_range: Tuple[int, int] = (0, 0)
        self.model_name: str = ""
        self.tflops: float = 0.0
        self.memory_gb: float = 0.0
        self.next_stage_url: Optional[str] = None
        self.is_first_stage: bool = False
        self.is_last_stage: bool = False
        self.total_tokens_processed: int = 0
        self.total_compute_time: float = 0.0

        # For the last stage: output head
        self.ln_f: Optional[nn.Module] = None
        self.output_head: Optional[nn.Module] = None

        # For the first stage: embedding
        self.embedding: Optional[nn.Module] = None

        # Pending results for async pipeline
        self.pending_results: Dict[str, asyncio.Future] = {}

    def benchmark(self):
        """Benchmark this device."""
        log.info(f"Benchmarking {self.device}...")
        self.tflops = benchmark_tflops(self.device, duration_seconds=2.0)
        self.memory_gb = get_memory_gb(self.device)
        log.info(f"  {self.tflops:.2f} TFLOPS, {self.memory_gb:.1f} GB memory")

    def load_layers(self, model_name: str, layer_start: int, layer_end: int,
                    n_total_layers: int, d_model: int = 512, vocab_size: int = 1000):
        """Load assigned model layers onto this device."""
        log.info(f"Loading {model_name} layers {layer_start}-{layer_end-1} "
                 f"onto {self.device}")

        self.model_name = model_name
        self.layer_range = (layer_start, layer_end)

        # Create demo layers (in production: load from HuggingFace/checkpoint)
        self.layers = nn.ModuleList([
            DemoTransformerLayer(d_model=d_model)
            for _ in range(layer_end - layer_start)
        ]).to(self.device)

        # First stage needs embedding
        if layer_start == 0:
            self.is_first_stage = True
            self.embedding = nn.Embedding(vocab_size, d_model).to(self.device)
            log.info("  (first stage: embedding loaded)")

        # Last stage needs output head
        if layer_end == n_total_layers:
            self.is_last_stage = True
            self.ln_f = nn.LayerNorm(d_model).to(self.device)
            self.output_head = nn.Linear(d_model, vocab_size, bias=False).to(self.device)
            log.info("  (last stage: output head loaded)")

        mem_used = sum(p.numel() * p.element_size() for p in self.layers.parameters()) / 1e9
        log.info(f"  Loaded {layer_end - layer_start} layers ({mem_used:.2f} GB)")

    @torch.no_grad()
    def forward(self, x: torch.Tensor, request_id: str = "") -> torch.Tensor:
        """Run forward pass on assigned layers."""
        t0 = time.time()
        x = x.to(self.device)

        for layer in self.layers:
            x = layer(x)

        elapsed = time.time() - t0
        self.total_tokens_processed += x.shape[0] * x.shape[1]
        self.total_compute_time += elapsed
        return x

    @torch.no_grad()
    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs (first stage only)."""
        return self.embedding(token_ids.to(self.device))

    @torch.no_grad()
    def output(self, x: torch.Tensor) -> torch.Tensor:
        """Produce logits (last stage only)."""
        x = self.ln_f(x)
        return self.output_head(x[:, -1])  # last token logits

    def stats(self) -> Dict:
        return {
            "unit_id": self.unit_id,
            "device": self.device,
            "tflops": self.tflops,
            "memory_gb": self.memory_gb,
            "layers": f"{self.layer_range[0]}-{self.layer_range[1]-1}",
            "model": self.model_name,
            "tokens_processed": self.total_tokens_processed,
            "compute_time": self.total_compute_time,
            "is_first": self.is_first_stage,
            "is_last": self.is_last_stage,
        }


# ---------------------------------------------------------------------------
# HTTP server (FastAPI)
# ---------------------------------------------------------------------------

def create_app(unit: ComputeUnitServer):
    """Create FastAPI app for the compute unit."""
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import JSONResponse

    app = FastAPI(title=f"ComputeUnit-{unit.unit_id}")

    @app.get("/health")
    async def health():
        return unit.stats()

    @app.post("/forward")
    async def forward(request: Request):
        """Receive activations, compute, return or forward to next stage."""
        body = await request.body()

        # Parse metadata from headers
        request_id = request.headers.get("X-Request-ID", "")
        is_tokens = request.headers.get("X-Input-Type", "activations") == "tokens"

        t0 = time.time()

        if is_tokens:
            # First stage: receive token IDs as JSON
            data = json.loads(body)
            token_ids = torch.tensor(data["token_ids"], dtype=torch.long)
            x = unit.embed(token_ids)
        else:
            # Middle/last stage: receive activation tensor
            x = deserialize_tensor(body, unit.device)

        # Forward through our layers
        x = unit.forward(x, request_id)

        elapsed_ms = (time.time() - t0) * 1000

        if unit.is_last_stage:
            # Produce logits and return as JSON
            logits = unit.output(x)
            probs = F.softmax(logits, dim=-1)
            top_token = logits.argmax(dim=-1).item()
            return JSONResponse({
                "request_id": request_id,
                "token": top_token,
                "logits_shape": list(logits.shape),
                "time_ms": elapsed_ms,
                "unit_id": unit.unit_id,
            })
        elif unit.next_stage_url:
            # Forward to next stage
            import aiohttp
            tensor_bytes = serialize_tensor(x.cpu())
            async with aiohttp.ClientSession() as session:
                headers = {
                    "X-Request-ID": request_id,
                    "X-Input-Type": "activations",
                    "Content-Type": "application/octet-stream",
                }
                async with session.post(
                    f"{unit.next_stage_url}/forward",
                    data=tensor_bytes, headers=headers,
                ) as resp:
                    result = await resp.json()
                    result["pipeline_time_ms"] = result.get("time_ms", 0) + elapsed_ms
                    result[f"stage_{unit.unit_id}_ms"] = elapsed_ms
                    return JSONResponse(result)
        else:
            # Return activations (for testing without full pipeline)
            tensor_bytes = serialize_tensor(x.cpu())
            return Response(
                content=tensor_bytes,
                media_type="application/octet-stream",
                headers={"X-Time-Ms": str(elapsed_ms)},
            )

    @app.post("/load")
    async def load_model(request: Request):
        """Load model layers as assigned by orchestrator."""
        config = await request.json()
        unit.load_layers(
            model_name=config["model_name"],
            layer_start=config["layer_start"],
            layer_end=config["layer_end"],
            n_total_layers=config["n_total_layers"],
            d_model=config.get("d_model", 512),
            vocab_size=config.get("vocab_size", 1000),
        )
        if "next_stage_url" in config:
            unit.next_stage_url = config["next_stage_url"]
        return {"status": "loaded", **unit.stats()}

    @app.post("/set_next")
    async def set_next(request: Request):
        """Set the URL of the next pipeline stage."""
        data = await request.json()
        unit.next_stage_url = data.get("next_stage_url")
        return {"status": "ok", "next": unit.next_stage_url}

    return app


# ---------------------------------------------------------------------------
# Local pipeline test (multiple stages in one process)
# ---------------------------------------------------------------------------

def test_local_pipeline():
    """Test a 3-stage pipeline locally (no HTTP, direct function calls)."""
    print("="*60)
    print("  LOCAL PIPELINE TEST (no network)")
    print("="*60)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    d_model = 256
    n_layers = 6
    vocab_size = 100

    # Create 3 compute units simulating different hardware
    units = []
    configs = [
        ("stage-0-gpu", 0, 3),    # GPU: layers 0-2
        ("stage-1-gpu", 3, 5),    # GPU: layers 3-4
        ("stage-2-cpu", 5, 6),    # CPU: layer 5
    ]

    for name, start, end in configs:
        u = ComputeUnitServer(port=0, device=device)
        u.unit_id = name
        u.tflops = 10.0 if "gpu" in name else 1.0
        u.load_layers("demo-model", start, end, n_layers, d_model, vocab_size)
        units.append(u)
        print(f"  {name}: layers {start}-{end-1} on {device}")

    # Generate a sequence of random tokens
    batch_size = 2
    seq_len = 16
    token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"\n  Input: batch={batch_size}, seq={seq_len}, tokens shape={token_ids.shape}")

    # Run through pipeline
    t0 = time.time()

    # Stage 0: embed + forward
    x = units[0].embed(token_ids)
    x = units[0].forward(x)
    print(f"  Stage 0: {x.shape}, {(time.time()-t0)*1000:.1f}ms")

    # Stage 1: forward
    t1 = time.time()
    x = units[1].forward(x)
    print(f"  Stage 1: {x.shape}, {(time.time()-t1)*1000:.1f}ms")

    # Stage 2: forward + output
    t2 = time.time()
    x = units[2].forward(x)
    logits = units[2].output(x)
    print(f"  Stage 2: logits {logits.shape}, {(time.time()-t2)*1000:.1f}ms")

    total_ms = (time.time() - t0) * 1000
    predicted_token = logits.argmax(dim=-1)
    print(f"\n  Total pipeline: {total_ms:.1f}ms")
    print(f"  Predicted tokens: {predicted_token.tolist()}")

    # Verify: run all layers in one shot and compare
    print("\n  Verifying against single-model forward...")
    all_layers = nn.ModuleList()
    for u in units:
        all_layers.extend(u.layers)
    x_verify = units[0].embedding(token_ids.to(device))
    for layer in all_layers:
        x_verify = layer(x_verify)
    logits_verify = units[2].output(x_verify)
    match = torch.allclose(logits, logits_verify, atol=1e-4)
    print(f"  Pipeline == single-model: {match} ✓" if match else
          f"  Pipeline != single-model: MISMATCH ✗ (max diff: {(logits-logits_verify).abs().max():.6f})")

    # Stats
    print("\n  Unit stats:")
    for u in units:
        s = u.stats()
        print(f"    {s['unit_id']}: {s['tokens_processed']} tokens, "
              f"{s['compute_time']*1000:.1f}ms compute")

    print("\nDone.")


# ---------------------------------------------------------------------------
# HTTP pipeline test (multiple processes)
# ---------------------------------------------------------------------------

def test_http_pipeline(n_stages=3, base_port=50051):
    """Test pipeline with actual HTTP transport between stages."""
    import subprocess
    import aiohttp

    print("="*60)
    print("  HTTP PIPELINE TEST")
    print("="*60)

    d_model = 256
    n_layers = 6
    vocab_size = 100
    layers_per_stage = n_layers // n_stages

    # Start compute unit servers
    processes = []
    ports = [base_port + i for i in range(n_stages)]

    for i in range(n_stages):
        port = ports[i]
        cmd = [
            "python3", __file__,
            "--serve", "--port", str(port),
            "--device", "cpu",  # use CPU for testing
        ]
        log.info(f"Starting stage {i} on port {port}")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        processes.append(p)

    # Wait for servers to start
    import time as _time
    _time.sleep(3)

    async def run_test():
        async with aiohttp.ClientSession() as session:
            # Load model on each stage
            for i in range(n_stages):
                start = i * layers_per_stage
                end = start + layers_per_stage
                if i == n_stages - 1:
                    end = n_layers  # last stage gets remaining

                next_url = f"http://localhost:{ports[i+1]}" if i < n_stages - 1 else None

                config = {
                    "model_name": "demo-test",
                    "layer_start": start,
                    "layer_end": end,
                    "n_total_layers": n_layers,
                    "d_model": d_model,
                    "vocab_size": vocab_size,
                }
                if next_url:
                    config["next_stage_url"] = next_url

                async with session.post(
                    f"http://localhost:{ports[i]}/load", json=config
                ) as resp:
                    result = await resp.json()
                    print(f"  Stage {i} loaded: {result.get('layers', '?')}")

            # Send inference request to first stage
            token_ids = torch.randint(0, vocab_size, (1, 8)).tolist()
            headers = {
                "X-Request-ID": "test-001",
                "X-Input-Type": "tokens",
            }
            t0 = _time.time()
            async with session.post(
                f"http://localhost:{ports[0]}/forward",
                json={"token_ids": token_ids},
                headers=headers,
            ) as resp:
                result = await resp.json()
                elapsed = (_time.time() - t0) * 1000
                print(f"\n  Result: token={result.get('token')}, "
                      f"pipeline={elapsed:.1f}ms")
                for key, val in result.items():
                    if key.startswith("stage_"):
                        print(f"    {key}: {val:.1f}ms")

    try:
        asyncio.run(run_test())
    finally:
        for p in processes:
            p.terminate()
            p.wait()

    print("\nDone.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Unit Agent")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--orchestrator", type=str, default="http://localhost:8080")
    parser.add_argument("--serve", action="store_true", help="Start HTTP server")
    parser.add_argument("--test-local", action="store_true", help="Test local pipeline")
    parser.add_argument("--test-http", action="store_true", help="Test HTTP pipeline")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark device")
    args = parser.parse_args()

    if args.test_local:
        test_local_pipeline()
    elif args.test_http:
        test_http_pipeline()
    elif args.benchmark:
        unit = ComputeUnitServer(args.port, args.device, args.orchestrator)
        unit.benchmark()
    elif args.serve:
        unit = ComputeUnitServer(args.port, args.device, args.orchestrator)
        app = create_app(unit)
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
    else:
        # Default: run local pipeline test
        test_local_pipeline()
