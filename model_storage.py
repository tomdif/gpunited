"""
Model Storage Layer
====================
Persistent storage for model weights that survives compute unit dropout.
Handles sharding, caching, distribution, and recovery.

Three-tier architecture:
  Tier 1: Unit memory (VRAM/RAM) — volatile, fast
  Tier 2: Unit local disk cache — semi-persistent, medium
  Tier 3: Central storage — permanent, source of truth

Usage:
    storage = LocalStorageBackend("/data/models")
    manager = ModelManager(storage)

    # Upload and shard a model
    manager.upload_model("my-model", "/path/to/model/", n_shards=3)

    # Load onto compute units
    manager.distribute_model("my-model", unit_assignments)

    # Handle unit failure
    manager.handle_unit_failure("my-model", failed_unit_id, replacement_unit)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import struct
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

log = logging.getLogger("model_storage")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class ShardInfo:
    """Metadata for a single model shard (a range of layers)."""
    shard_id: int
    layer_start: int
    layer_end: int              # exclusive
    filename: str
    size_bytes: int
    checksum: str               # SHA-256 of the file
    includes_embed: bool = False
    includes_head: bool = False


@dataclass
class ModelManifest:
    """Complete metadata for a stored model."""
    model_name: str
    num_layers: int
    hidden_dim: int
    num_heads: int
    vocab_size: int
    num_shards: int
    total_size_bytes: int
    shards: List[ShardInfo]
    upload_time: float = 0.0
    format: str = "safetensors"   # safetensors, pytorch, gguf
    quantization: str = "fp16"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "ModelManifest":
        d = json.loads(s)
        d["shards"] = [ShardInfo(**s) for s in d["shards"]]
        return cls(**d)


@dataclass
class ShardLocation:
    """Tracks where a shard currently lives."""
    shard_id: int
    model_name: str
    # Which units have this shard loaded in memory (Tier 1)
    loaded_units: Set[str] = field(default_factory=set)
    # Which units have this shard cached on disk (Tier 2)
    cached_units: Set[str] = field(default_factory=set)
    # Whether it exists in central storage (Tier 3)
    in_central: bool = True


# ---------------------------------------------------------------------------
# Storage backends
# ---------------------------------------------------------------------------

class StorageBackend(ABC):
    """Abstract interface for persistent model storage."""

    @abstractmethod
    def store_shard(self, model_name: str, shard: ShardInfo, data: bytes) -> bool:
        """Store a shard's weight data."""
        pass

    @abstractmethod
    def load_shard(self, model_name: str, shard: ShardInfo) -> Optional[bytes]:
        """Load a shard's weight data."""
        pass

    @abstractmethod
    def delete_model(self, model_name: str) -> bool:
        """Delete all shards for a model."""
        pass

    @abstractmethod
    def has_shard(self, model_name: str, shard: ShardInfo) -> bool:
        """Check if a shard exists."""
        pass

    @abstractmethod
    def store_manifest(self, manifest: ModelManifest) -> bool:
        """Store model manifest."""
        pass

    @abstractmethod
    def load_manifest(self, model_name: str) -> Optional[ModelManifest]:
        """Load model manifest."""
        pass

    @abstractmethod
    def list_models(self) -> List[str]:
        """List all stored models."""
        pass


class LocalStorageBackend(StorageBackend):
    """Stores models on the orchestrator's local filesystem."""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _model_dir(self, model_name: str) -> Path:
        return self.base_path / model_name

    def store_shard(self, model_name: str, shard: ShardInfo, data: bytes) -> bool:
        model_dir = self._model_dir(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / shard.filename
        path.write_bytes(data)
        log.info(f"Stored shard {shard.shard_id} for {model_name}: "
                 f"{len(data)/1e6:.1f} MB → {path}")
        return True

    def load_shard(self, model_name: str, shard: ShardInfo) -> Optional[bytes]:
        path = self._model_dir(model_name) / shard.filename
        if path.exists():
            return path.read_bytes()
        return None

    def delete_model(self, model_name: str) -> bool:
        model_dir = self._model_dir(model_name)
        if model_dir.exists():
            shutil.rmtree(model_dir)
            return True
        return False

    def has_shard(self, model_name: str, shard: ShardInfo) -> bool:
        return (self._model_dir(model_name) / shard.filename).exists()

    def store_manifest(self, manifest: ModelManifest) -> bool:
        model_dir = self._model_dir(manifest.model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "manifest.json").write_text(manifest.to_json())
        return True

    def load_manifest(self, model_name: str) -> Optional[ModelManifest]:
        path = self._model_dir(model_name) / "manifest.json"
        if path.exists():
            return ModelManifest.from_json(path.read_text())
        return None

    def list_models(self) -> List[str]:
        models = []
        for d in self.base_path.iterdir():
            if d.is_dir() and (d / "manifest.json").exists():
                models.append(d.name)
        return models


# ---------------------------------------------------------------------------
# Model Sharder — splits a model into layer-group shards
# ---------------------------------------------------------------------------

class ModelSharder:
    """Splits a PyTorch model into shards by layer groups."""

    @staticmethod
    def shard_state_dict(
        state_dict: Dict[str, torch.Tensor],
        num_layers: int,
        num_shards: int,
        model_name: str,
    ) -> Tuple[ModelManifest, List[Tuple[ShardInfo, bytes]]]:
        """Split a state dict into shards.

        Assumes keys follow the pattern:
          layers.{i}.* — layer weights
          embed.*      — embedding weights
          head.*       — output head weights
          ln_f.*       — final layer norm
        """
        layers_per_shard = math.ceil(num_layers / num_shards)

        # Categorize keys
        layer_keys = {}  # layer_idx -> list of (key, tensor)
        embed_keys = []  # (key, tensor)
        head_keys = []

        for key, tensor in state_dict.items():
            assigned = False
            for i in range(num_layers):
                if f"layers.{i}." in key or f"blocks.{i}." in key:
                    layer_keys.setdefault(i, []).append((key, tensor))
                    assigned = True
                    break
            if not assigned:
                if "embed" in key:
                    embed_keys.append((key, tensor))
                else:
                    head_keys.append((key, tensor))

        # Build shards
        shards = []
        shard_data_list = []
        total_size = 0

        # Detect model dims from first layer
        hidden_dim = 0
        vocab_size = 0
        num_heads = 0
        for key, tensor in state_dict.items():
            if "q" in key and "weight" in key and len(tensor.shape) == 2:
                hidden_dim = tensor.shape[0]
                break
        for key, tensor in embed_keys:
            if len(tensor.shape) == 2:
                vocab_size = tensor.shape[0]
                hidden_dim = hidden_dim or tensor.shape[1]
                break

        for shard_idx in range(num_shards):
            layer_start = shard_idx * layers_per_shard
            layer_end = min(layer_start + layers_per_shard, num_layers)

            # Collect tensors for this shard
            shard_tensors = {}
            for layer_idx in range(layer_start, layer_end):
                for key, tensor in layer_keys.get(layer_idx, []):
                    shard_tensors[key] = tensor

            # First shard gets embedding
            includes_embed = (shard_idx == 0)
            if includes_embed:
                for key, tensor in embed_keys:
                    shard_tensors[key] = tensor

            # Last shard gets head + ln_f
            includes_head = (shard_idx == num_shards - 1)
            if includes_head:
                for key, tensor in head_keys:
                    shard_tensors[key] = tensor

            # Serialize
            buf = _serialize_state_dict(shard_tensors)
            checksum = hashlib.sha256(buf).hexdigest()[:16]

            filename = f"shard_{shard_idx:03d}_layers_{layer_start}_{layer_end}.bin"
            shard = ShardInfo(
                shard_id=shard_idx,
                layer_start=layer_start,
                layer_end=layer_end,
                filename=filename,
                size_bytes=len(buf),
                checksum=checksum,
                includes_embed=includes_embed,
                includes_head=includes_head,
            )
            shards.append(shard)
            shard_data_list.append((shard, buf))
            total_size += len(buf)

        manifest = ModelManifest(
            model_name=model_name,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            vocab_size=vocab_size,
            num_shards=num_shards,
            total_size_bytes=total_size,
            shards=shards,
            upload_time=time.time(),
        )

        return manifest, shard_data_list

    @staticmethod
    def auto_shard_count(total_size_bytes: int, max_shard_gb: float = 4.0) -> int:
        """Determine optimal shard count based on size."""
        max_shard_bytes = max_shard_gb * 1e9
        return max(1, math.ceil(total_size_bytes / max_shard_bytes))


def _serialize_state_dict(state_dict: Dict[str, torch.Tensor]) -> bytes:
    """Serialize a state dict to bytes (simple format)."""
    import io
    buf = io.BytesIO()
    # Header: number of tensors
    buf.write(struct.pack("I", len(state_dict)))
    for key, tensor in state_dict.items():
        # Key
        key_bytes = key.encode("utf-8")
        buf.write(struct.pack("I", len(key_bytes)))
        buf.write(key_bytes)
        # Shape
        shape = tensor.shape
        buf.write(struct.pack("I", len(shape)))
        for s in shape:
            buf.write(struct.pack("Q", s))
        # Dtype
        dtype_str = str(tensor.dtype).encode("utf-8")
        buf.write(struct.pack("I", len(dtype_str)))
        buf.write(dtype_str)
        # Data
        data = tensor.contiguous().cpu().numpy().tobytes()
        buf.write(struct.pack("Q", len(data)))
        buf.write(data)
    return buf.getvalue()


def _deserialize_state_dict(data: bytes, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Deserialize bytes back to a state dict."""
    import io
    import numpy as np
    buf = io.BytesIO(data)
    n_tensors = struct.unpack("I", buf.read(4))[0]
    state_dict = {}
    for _ in range(n_tensors):
        # Key
        key_len = struct.unpack("I", buf.read(4))[0]
        key = buf.read(key_len).decode("utf-8")
        # Shape
        ndim = struct.unpack("I", buf.read(4))[0]
        shape = tuple(struct.unpack("Q", buf.read(8))[0] for _ in range(ndim))
        # Dtype
        dtype_len = struct.unpack("I", buf.read(4))[0]
        dtype_str = buf.read(dtype_len).decode("utf-8")
        # Data
        data_len = struct.unpack("Q", buf.read(8))[0]
        raw = buf.read(data_len)
        # Convert
        np_dtype = np.float32 if "float32" in dtype_str else np.float16
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        state_dict[key] = torch.from_numpy(arr.copy()).to(device)
    return state_dict


# ---------------------------------------------------------------------------
# Model Manager — orchestrates storage, sharding, distribution, recovery
# ---------------------------------------------------------------------------

class ModelManager:
    """Manages model lifecycle: upload, shard, distribute, recover."""

    def __init__(self, storage: StorageBackend, cache_dir: str = "/tmp/fabric_cache"):
        self.storage = storage
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.locations: Dict[str, Dict[int, ShardLocation]] = {}  # model -> shard_id -> location
        self.manifests: Dict[str, ModelManifest] = {}

    def upload_model(self, model_name: str, model: nn.Module,
                     num_layers: int, num_shards: int = 0) -> ModelManifest:
        """Upload a PyTorch model: shard and store."""
        state_dict = model.state_dict()
        total_size = sum(t.numel() * t.element_size() for t in state_dict.values())

        if num_shards == 0:
            num_shards = ModelSharder.auto_shard_count(total_size)

        log.info(f"Uploading {model_name}: {total_size/1e6:.1f}MB → {num_shards} shards")

        manifest, shard_data = ModelSharder.shard_state_dict(
            state_dict, num_layers, num_shards, model_name)

        # Store manifest
        self.storage.store_manifest(manifest)

        # Store shards
        for shard, data in shard_data:
            self.storage.store_shard(model_name, shard, data)

        # Track locations
        self.manifests[model_name] = manifest
        self.locations[model_name] = {
            s.shard_id: ShardLocation(
                shard_id=s.shard_id, model_name=model_name, in_central=True)
            for s in manifest.shards
        }

        log.info(f"Uploaded {model_name}: {num_shards} shards, {total_size/1e6:.1f}MB total")
        return manifest

    def upload_from_path(self, model_name: str, model_path: str,
                         num_layers: int, num_shards: int = 0) -> ModelManifest:
        """Upload a model from a saved state dict file."""
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        total_size = sum(t.numel() * t.element_size() for t in state_dict.values())

        if num_shards == 0:
            num_shards = ModelSharder.auto_shard_count(total_size)

        manifest, shard_data = ModelSharder.shard_state_dict(
            state_dict, num_layers, num_shards, model_name)

        self.storage.store_manifest(manifest)
        for shard, data in shard_data:
            self.storage.store_shard(model_name, shard, data)

        self.manifests[model_name] = manifest
        self.locations[model_name] = {
            s.shard_id: ShardLocation(
                shard_id=s.shard_id, model_name=model_name, in_central=True)
            for s in manifest.shards
        }

        return manifest

    def get_shard_data(self, model_name: str, shard_id: int) -> Optional[bytes]:
        """Get shard data, checking cache first."""
        manifest = self.manifests.get(model_name) or self.storage.load_manifest(model_name)
        if not manifest or shard_id >= len(manifest.shards):
            return None

        shard = manifest.shards[shard_id]

        # Check local cache
        cache_path = self.cache_dir / model_name / shard.filename
        if cache_path.exists():
            data = cache_path.read_bytes()
            # Verify checksum
            if hashlib.sha256(data).hexdigest()[:16] == shard.checksum:
                return data
            else:
                log.warning(f"Cache corruption for {model_name} shard {shard_id}, re-fetching")
                cache_path.unlink()

        # Load from central storage
        data = self.storage.load_shard(model_name, shard)
        if data:
            # Cache locally
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(data)

        return data

    def get_shard_state_dict(self, model_name: str, shard_id: int,
                              device: str = "cpu") -> Optional[Dict[str, torch.Tensor]]:
        """Get shard as a state dict ready to load."""
        data = self.get_shard_data(model_name, shard_id)
        if data:
            return _deserialize_state_dict(data, device)
        return None

    def mark_loaded(self, model_name: str, shard_id: int, unit_id: str):
        """Mark that a unit has loaded a shard into memory."""
        if model_name in self.locations and shard_id in self.locations[model_name]:
            self.locations[model_name][shard_id].loaded_units.add(unit_id)

    def mark_unloaded(self, model_name: str, shard_id: int, unit_id: str):
        """Mark that a unit no longer has a shard in memory."""
        if model_name in self.locations and shard_id in self.locations[model_name]:
            self.locations[model_name][shard_id].loaded_units.discard(unit_id)

    def handle_unit_failure(self, unit_id: str) -> List[Tuple[str, int]]:
        """Handle a unit going offline. Returns list of (model, shard_id) needing reassignment."""
        orphaned = []
        for model_name, shards in self.locations.items():
            for shard_id, loc in shards.items():
                if unit_id in loc.loaded_units:
                    loc.loaded_units.discard(unit_id)
                    if not loc.loaded_units:
                        # No unit has this shard loaded — needs reassignment
                        orphaned.append((model_name, shard_id))
                        log.warning(f"Shard {model_name}/{shard_id} orphaned "
                                    f"(was on {unit_id})")
        return orphaned

    def get_reload_plan(self, model_name: str, shard_id: int,
                        available_units: List[Dict]) -> Optional[Dict]:
        """Plan how to reload an orphaned shard onto a new unit."""
        manifest = self.manifests.get(model_name)
        if not manifest or shard_id >= len(manifest.shards):
            return None

        shard = manifest.shards[shard_id]
        mem_needed_gb = shard.size_bytes / 1e9 * 2  # rough: weights + workspace

        # Find best unit: most memory available, highest TFLOPS
        candidates = [u for u in available_units
                      if u.get("available_memory_gb", 0) >= mem_needed_gb]

        if not candidates:
            log.error(f"No unit with enough memory for {model_name} shard {shard_id} "
                      f"({mem_needed_gb:.1f}GB needed)")
            return None

        best = max(candidates, key=lambda u: u.get("tflops", 0))

        return {
            "model_name": model_name,
            "shard_id": shard_id,
            "target_unit": best["unit_id"],
            "target_address": best["address"],
            "shard_info": asdict(shard),
            "est_download_seconds": shard.size_bytes / 1e8,  # ~100MB/s estimate
        }

    def list_models(self) -> List[Dict]:
        """List all available models with metadata."""
        models = []
        for name in self.storage.list_models():
            manifest = self.storage.load_manifest(name)
            if manifest:
                loaded_shards = 0
                if name in self.locations:
                    loaded_shards = sum(1 for loc in self.locations[name].values()
                                        if loc.loaded_units)
                models.append({
                    "name": manifest.model_name,
                    "layers": manifest.num_layers,
                    "hidden_dim": manifest.hidden_dim,
                    "size_mb": manifest.total_size_bytes / 1e6,
                    "shards": manifest.num_shards,
                    "loaded_shards": loaded_shards,
                    "quantization": manifest.quantization,
                })
        return models

    def status(self, model_name: str) -> Dict:
        """Detailed status of a model's shards."""
        manifest = self.manifests.get(model_name) or self.storage.load_manifest(model_name)
        if not manifest:
            return {"error": "model not found"}

        shard_status = []
        for shard in manifest.shards:
            loc = self.locations.get(model_name, {}).get(shard.shard_id)
            shard_status.append({
                "shard_id": shard.shard_id,
                "layers": f"{shard.layer_start}-{shard.layer_end-1}",
                "size_mb": shard.size_bytes / 1e6,
                "in_central": loc.in_central if loc else True,
                "loaded_on": list(loc.loaded_units) if loc else [],
                "cached_on": list(loc.cached_units) if loc else [],
            })

        return {
            "model_name": model_name,
            "total_size_mb": manifest.total_size_bytes / 1e6,
            "shards": shard_status,
        }


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_storage():
    """Test the full storage lifecycle."""
    print("=" * 60)
    print("  MODEL STORAGE TEST")
    print("=" * 60)

    # Setup
    import tempfile
    tmpdir = tempfile.mkdtemp()
    storage = LocalStorageBackend(os.path.join(tmpdir, "models"))
    manager = ModelManager(storage, cache_dir=os.path.join(tmpdir, "cache"))

    # Create a small demo model
    from compute_unit import DemoTransformerLayer
    embed = nn.Embedding(1000, 256)
    layers = nn.ModuleList([DemoTransformerLayer(256, 8) for _ in range(8)])
    ln_f = nn.LayerNorm(256)
    head = nn.Linear(256, 1000, bias=False)

    all_params = list(embed.parameters()) + list(layers.parameters()) + list(ln_f.parameters()) + list(head.parameters())
    total_params = sum(p.numel() for p in all_params)
    total_bytes = sum(p.numel() * p.element_size() for p in all_params)
    print(f"\n  Demo model: {total_params:,} params, {total_bytes/1e6:.1f}MB")

    # Upload and shard
    print("\n--- Upload & Shard ---")
    state_dict = {}
    for key, val in embed.state_dict().items():
        state_dict[f"embed.{key}"] = val
    for i, layer in enumerate(layers):
        for key, val in layer.state_dict().items():
            state_dict[f"layers.{i}.{key}"] = val
    for key, val in ln_f.state_dict().items():
        state_dict[f"ln_f.{key}"] = val
    for key, val in head.state_dict().items():
        state_dict[f"head.{key}"] = val

    # Manually shard since we have a custom model
    manifest, shard_data = ModelSharder.shard_state_dict(
        state_dict, num_layers=8, num_shards=3, model_name="demo-test")

    storage.store_manifest(manifest)
    for shard, data in shard_data:
        storage.store_shard("demo-test", shard, data)

    manager.manifests["demo-test"] = manifest
    manager.locations["demo-test"] = {
        s.shard_id: ShardLocation(shard_id=s.shard_id, model_name="demo-test", in_central=True)
        for s in manifest.shards
    }

    print(f"  Uploaded {manifest.model_name}: {manifest.num_shards} shards")
    for shard in manifest.shards:
        embed_tag = " [+embed]" if shard.includes_embed else ""
        head_tag = " [+head]" if shard.includes_head else ""
        print(f"    Shard {shard.shard_id}: layers {shard.layer_start}-{shard.layer_end-1}, "
              f"{shard.size_bytes/1e6:.2f}MB{embed_tag}{head_tag}")

    # List models
    print("\n--- List Models ---")
    models = manager.list_models()
    for m in models:
        print(f"  {m['name']}: {m['layers']} layers, {m['size_mb']:.1f}MB, "
              f"{m['shards']} shards")

    # Load a shard
    print("\n--- Load Shard ---")
    sd = manager.get_shard_state_dict("demo-test", 0, "cpu")
    if sd:
        print(f"  Shard 0 loaded: {len(sd)} tensors")
        for key in list(sd.keys())[:5]:
            print(f"    {key}: {sd[key].shape}")
        if len(sd) > 5:
            print(f"    ... and {len(sd)-5} more")

    # Simulate unit assignment
    print("\n--- Simulate Unit Assignment ---")
    manager.mark_loaded("demo-test", 0, "gpu-4090-a")
    manager.mark_loaded("demo-test", 1, "gpu-4090-b")
    manager.mark_loaded("demo-test", 2, "cpu-server")
    status = manager.status("demo-test")
    for s in status["shards"]:
        print(f"  Shard {s['shard_id']} ({s['layers']}): loaded on {s['loaded_on']}")

    # Simulate unit failure
    print("\n--- Simulate Unit Failure ---")
    orphaned = manager.handle_unit_failure("gpu-4090-b")
    print(f"  gpu-4090-b failed → {len(orphaned)} orphaned shards")
    for model, sid in orphaned:
        print(f"    {model} shard {sid} needs reassignment")

    # Plan reload
    available = [
        {"unit_id": "gpu-3060", "address": "http://localhost:50053",
         "tflops": 13.0, "available_memory_gb": 12.0},
        {"unit_id": "cpu-desktop", "address": "http://localhost:50054",
         "tflops": 1.5, "available_memory_gb": 32.0},
    ]
    for model, sid in orphaned:
        plan = manager.get_reload_plan(model, sid, available)
        if plan:
            print(f"    → Reload shard {sid} onto {plan['target_unit']} "
                  f"(est {plan['est_download_seconds']:.1f}s)")

    # Verify data integrity
    print("\n--- Verify Integrity ---")
    for shard in manifest.shards:
        data = manager.get_shard_data("demo-test", shard.shard_id)
        if data:
            checksum = hashlib.sha256(data).hexdigest()[:16]
            ok = checksum == shard.checksum
            print(f"  Shard {shard.shard_id}: {'✓' if ok else '✗'} "
                  f"(expected {shard.checksum}, got {checksum})")

    # Cleanup
    shutil.rmtree(tmpdir)
    print("\nDone.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_storage()
