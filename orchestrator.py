"""
Compute Fabric Orchestrator
============================
The brain of the distributed compute fabric. Turns heterogeneous,
unreliable GPU/CPU nodes into a seamless unified compute resource.

Core responsibilities:
  1. DISCOVER  - Register compute units, benchmark TFLOPS, measure latency
  2. PLAN      - Assign model layers to units proportional to TFLOPS
  3. ROUTE     - Direct inference requests through the pipeline
  4. HEAL      - Detect failures, reassign work, maintain uptime
  5. METER     - Track TFLOP-hours consumed per unit, bill users

The orchestrator treats GPUs and CPUs identically — everything is
measured in TFLOPS. A 4090 at 83 TFLOPS gets 27 layers. A 32-core
CPU at 3 TFLOPS gets 1 layer. Both keep pace in the pipeline.

Usage:
    # Start orchestrator
    python orchestrator.py --port 8080

    # In another terminal, register a compute unit
    python compute_unit.py --orchestrator localhost:8080

    # Submit inference
    python client.py --prompt "Hello world"
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import logging
import math
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("orchestrator")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class DeviceType(str, Enum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"
    ROCm = "rocm"


class UnitStatus(str, Enum):
    ONLINE = "online"
    BUSY = "busy"
    DRAINING = "draining"  # finishing current work, won't accept new
    OFFLINE = "offline"


class SpeedTier(str, Enum):
    """Hardware speed tiers. Units only pipeline within the same tier."""
    A = "A"   # Datacenter:   100+ TFLOPS (H100, A100)        < 5ms/token
    B = "B"   # Prosumer:     20-100 TFLOPS (4090, 3090, A6000) < 50ms/token
    C = "C"   # Consumer:     5-20 TFLOPS (3060, Mac GPU)       < 200ms/token
    D = "D"   # CPU/low-end:  <5 TFLOPS (CPUs, laptops)        batch only


def classify_speed_tier(tflops: float) -> SpeedTier:
    """Assign a speed tier based on measured TFLOPS."""
    if tflops >= 100:
        return SpeedTier.A
    elif tflops >= 20:
        return SpeedTier.B
    elif tflops >= 5:
        return SpeedTier.C
    else:
        return SpeedTier.D


# Which tiers can pipeline together (max ~4x speed difference within group)
COMPATIBLE_TIERS: Dict[SpeedTier, Set[SpeedTier]] = {
    SpeedTier.A: {SpeedTier.A},                      # datacenter only with datacenter
    SpeedTier.B: {SpeedTier.B, SpeedTier.C},          # prosumer can mix with consumer
    SpeedTier.C: {SpeedTier.B, SpeedTier.C},          # consumer can mix with prosumer
    SpeedTier.D: {SpeedTier.D},                       # CPU only with CPU (or batch jobs)
}

# Tier-specific user pricing multipliers
TIER_PRICE_MULT: Dict[SpeedTier, float] = {
    SpeedTier.A: 1.5,   # premium for low latency
    SpeedTier.B: 1.0,   # baseline
    SpeedTier.C: 0.7,   # discount for slower
    SpeedTier.D: 0.3,   # cheap batch compute
}


@dataclass
class ComputeUnit:
    """A single compute provider (one GPU or CPU pool)."""
    unit_id: str
    device_type: DeviceType
    tflops: float                    # measured, not advertised
    memory_gb: float                 # available VRAM or RAM
    memory_used_gb: float = 0.0
    speed_tier: SpeedTier = SpeedTier.D
    status: UnitStatus = UnitStatus.ONLINE
    address: str = ""                # host:port for gRPC
    region: str = ""                 # geographic region
    latency_ms: Dict[str, float] = field(default_factory=dict)  # ping to other units
    assigned_layers: List[int] = field(default_factory=list)
    model_loaded: str = ""           # which model is loaded
    utilization: float = 0.0         # 0.0-1.0 current utilization
    last_heartbeat: float = 0.0
    total_tflop_hours: float = 0.0   # lifetime compute delivered
    session_tflop_hours: float = 0.0 # current session
    stake_amount: float = 0.0        # staked tokens (for crypto mode)
    reputation_score: float = 1.0    # 0.0-1.0
    errors: int = 0

    @property
    def available_memory_gb(self) -> float:
        return self.memory_gb - self.memory_used_gb

    @property
    def is_alive(self) -> bool:
        return (time.time() - self.last_heartbeat) < 30.0  # 30s timeout


@dataclass
class Pipeline:
    """A pipeline of compute units processing a model."""
    pipeline_id: str
    model_name: str
    stages: List[PipelineStage]
    total_tflops: float
    created_at: float = field(default_factory=time.time)
    requests_served: int = 0
    status: str = "active"


@dataclass
class PipelineStage:
    """One stage in the pipeline — a compute unit running a range of layers."""
    unit_id: str
    layer_start: int
    layer_end: int         # exclusive
    tflops: float
    est_time_per_token_ms: float


@dataclass
class InferenceRequest:
    """A user's inference request."""
    request_id: str
    model_name: str
    prompt: str
    max_tokens: int = 256
    priority: str = "balanced"  # "speed", "balanced", "cost"
    pipeline_id: Optional[str] = None
    status: str = "queued"
    tokens_generated: int = 0
    start_time: float = 0.0
    tflop_hours_consumed: float = 0.0
    cost_usd: float = 0.0


@dataclass
class MeteringRecord:
    """Billing record for compute consumed."""
    unit_id: str
    interval_start: float
    interval_end: float
    tflops_delivered: float
    memory_gb_used: float
    tflop_hours: float


# ---------------------------------------------------------------------------
# Model registry — what models are available and their requirements
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    name: str
    num_layers: int
    hidden_dim: int
    num_heads: int
    param_count_b: float         # billions
    min_memory_gb: float         # minimum total memory needed (quantized)
    flops_per_token: float       # TFLOPS needed per token per layer
    quantization: str = "fp16"


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "llama-7b": ModelSpec("llama-7b", 32, 4096, 32, 7.0, 14.0, 0.014),
    "llama-7b-q4": ModelSpec("llama-7b-q4", 32, 4096, 32, 7.0, 4.0, 0.007),
    "llama-13b-q4": ModelSpec("llama-13b-q4", 40, 5120, 40, 13.0, 7.5, 0.010),
    "llama-70b-q4": ModelSpec("llama-70b-q4", 80, 8192, 64, 70.0, 35.0, 0.035),
    "mistral-7b-q4": ModelSpec("mistral-7b-q4", 32, 4096, 32, 7.0, 4.0, 0.007),
}


# ---------------------------------------------------------------------------
# Pricing engine
# ---------------------------------------------------------------------------

class ProviderTier(str, Enum):
    BRONZE = "bronze"      # < 90% uptime
    SILVER = "silver"      # 90-95%
    GOLD = "gold"          # 95-99%
    PLATINUM = "platinum"  # 99%+


@dataclass
class PricingConfig:
    """All pricing parameters in one place."""
    # --- Provider: Availability fee (paid ALWAYS, covers electricity + wear) ---
    # Per-TFLOP-hr so a 83TF GPU earns ~$0.05/hr, a 3TF CPU earns ~$0.002/hr
    availability_fee_per_tflop_hr: float = 0.0006

    # --- Provider: Utilization fee (paid when compute is USED) ---
    utilization_fee_per_tflop_hr: float = 0.03

    # --- User pricing (what the user pays) ---
    spot_price_per_tflop_hr: float = 0.04
    ondemand_price_per_tflop_hr: float = 0.08
    priority_price_per_tflop_hr: float = 0.12

    # --- Dynamic pricing bounds ---
    min_price_multiplier: float = 0.5    # floor: 50% of base
    max_price_multiplier: float = 3.0    # cap: 300% of base

    # --- Platform margin ---
    platform_margin: float = 0.25        # 25% of user payments

    # --- Provider tier multipliers (on utilization fee) ---
    tier_multipliers: Dict[str, float] = field(default_factory=lambda: {
        "bronze": 1.0, "silver": 1.1, "gold": 1.2, "platinum": 1.3,
    })

    # --- Electricity cost estimates (USD per TFLOP-hr, for reference) ---
    est_electricity_per_tflop_hr: float = 0.0004  # ~$0.036/hr for 83TF GPU at $0.12/kWh


@dataclass
class ProviderEarnings:
    """Tracks a provider's earnings breakdown."""
    unit_id: str
    availability_hours: float = 0.0
    availability_earned: float = 0.0
    utilization_tflop_hours: float = 0.0
    utilization_earned: float = 0.0

    @property
    def total_earned(self) -> float:
        return self.availability_earned + self.utilization_earned


class PricingEngine:
    """Two-fee pricing: availability (always paid) + utilization (when used).

    Provider earnings:
      availability_fee = tflops × hours_online × availability_rate × tier_mult
      utilization_fee  = tflops_delivered × utilization_rate × tier_mult

    User cost:
      price = tflops_consumed × dynamic_rate(priority, supply/demand)

    Platform margin:
      user_payment - provider_payment = platform revenue
    """

    def __init__(self, config: Optional[PricingConfig] = None):
        self.config = config or PricingConfig()
        self.demand_multiplier = 1.0
        self.provider_earnings: Dict[str, ProviderEarnings] = {}

    def update_demand(self, total_tflops_available: float, total_tflops_busy: float):
        """Update dynamic pricing based on network utilization."""
        if total_tflops_available > 0:
            utilization = total_tflops_busy / total_tflops_available
            # Smooth curve: 0.5× at 0% util, 1× at 50%, 2× at 90%, 3× at 100%
            raw = 0.5 + utilization * 2.5
            self.demand_multiplier = max(
                self.config.min_price_multiplier,
                min(self.config.max_price_multiplier, raw)
            )
        else:
            self.demand_multiplier = self.config.max_price_multiplier

    # ── User-facing pricing ──

    def price_per_tflop_hour(self, priority: str = "balanced",
                              tier: SpeedTier = SpeedTier.B) -> float:
        """What the user pays per TFLOP-hour, adjusted by tier and demand."""
        base = {
            "cost": self.config.spot_price_per_tflop_hr,
            "spot": self.config.spot_price_per_tflop_hr,
            "balanced": self.config.ondemand_price_per_tflop_hr,
            "ondemand": self.config.ondemand_price_per_tflop_hr,
            "speed": self.config.priority_price_per_tflop_hr,
            "priority": self.config.priority_price_per_tflop_hr,
        }.get(priority, self.config.ondemand_price_per_tflop_hr)
        tier_mult = TIER_PRICE_MULT.get(tier, 1.0)
        return base * self.demand_multiplier * tier_mult

    def estimate_cost(self, tflops_needed: float, duration_hours: float,
                      priority: str = "balanced") -> float:
        """Estimate total user cost."""
        return tflops_needed * duration_hours * self.price_per_tflop_hour(priority)

    # ── Provider-facing pricing ──

    def get_tier(self, uptime_pct: float) -> str:
        """Determine provider tier from uptime percentage."""
        if uptime_pct >= 99.0:
            return "platinum"
        elif uptime_pct >= 95.0:
            return "gold"
        elif uptime_pct >= 90.0:
            return "silver"
        return "bronze"

    def tier_multiplier(self, tier: str) -> float:
        return self.config.tier_multipliers.get(tier, 1.0)

    def compute_availability_payment(self, tflops: float, hours_online: float,
                                     tier: str = "bronze") -> float:
        """What a provider earns just for being online."""
        return (tflops * hours_online
                * self.config.availability_fee_per_tflop_hr
                * self.tier_multiplier(tier))

    def compute_utilization_payment(self, tflops_delivered: float,
                                    tier: str = "bronze") -> float:
        """What a provider earns for compute actually used."""
        return (tflops_delivered
                * self.config.utilization_fee_per_tflop_hr
                * self.tier_multiplier(tier))

    # ── Earnings tracking ──

    def record_availability(self, unit_id: str, tflops: float,
                            hours: float, tier: str = "bronze"):
        """Record availability time for a provider."""
        if unit_id not in self.provider_earnings:
            self.provider_earnings[unit_id] = ProviderEarnings(unit_id=unit_id)
        e = self.provider_earnings[unit_id]
        payment = self.compute_availability_payment(tflops, hours, tier)
        e.availability_hours += hours
        e.availability_earned += payment

    def record_utilization(self, unit_id: str, tflop_hours: float,
                           tier: str = "bronze"):
        """Record compute delivery for a provider."""
        if unit_id not in self.provider_earnings:
            self.provider_earnings[unit_id] = ProviderEarnings(unit_id=unit_id)
        e = self.provider_earnings[unit_id]
        payment = self.compute_utilization_payment(tflop_hours, tier)
        e.utilization_tflop_hours += tflop_hours
        e.utilization_earned += payment

    def get_earnings(self, unit_id: str) -> Dict:
        """Get earnings breakdown for a provider."""
        e = self.provider_earnings.get(unit_id, ProviderEarnings(unit_id=unit_id))
        return {
            "unit_id": unit_id,
            "availability_hours": round(e.availability_hours, 2),
            "availability_earned": round(e.availability_earned, 4),
            "utilization_tflop_hours": round(e.utilization_tflop_hours, 2),
            "utilization_earned": round(e.utilization_earned, 4),
            "total_earned": round(e.total_earned, 4),
        }

    def network_economics(self, units: Dict[str, "ComputeUnit"]) -> Dict:
        """Summary of network-wide economics."""
        total_tflops = sum(u.tflops for u in units.values() if u.is_alive)
        busy_tflops = sum(u.tflops for u in units.values()
                          if u.status == UnitStatus.BUSY)
        utilization = busy_tflops / max(total_tflops, 1)

        # Hourly economics
        avail_cost_hr = sum(
            self.compute_availability_payment(u.tflops, 1.0, self.get_tier(100))
            for u in units.values() if u.is_alive
        )
        user_revenue_hr = busy_tflops * self.price_per_tflop_hour("balanced")
        provider_util_hr = busy_tflops * self.config.utilization_fee_per_tflop_hr

        return {
            "total_tflops": round(total_tflops, 1),
            "busy_tflops": round(busy_tflops, 1),
            "utilization": round(utilization * 100, 1),
            "demand_multiplier": round(self.demand_multiplier, 2),
            "hourly": {
                "user_revenue": round(user_revenue_hr, 2),
                "provider_availability_cost": round(avail_cost_hr, 2),
                "provider_utilization_cost": round(provider_util_hr, 2),
                "platform_margin": round(
                    user_revenue_hr - avail_cost_hr - provider_util_hr, 2),
            },
            "user_price_per_tflop_hr": {
                "spot": round(self.price_per_tflop_hour("spot"), 4),
                "ondemand": round(self.price_per_tflop_hour("ondemand"), 4),
                "priority": round(self.price_per_tflop_hour("priority"), 4),
            },
            "provider_rates": {
                "availability_per_tflop_hr": self.config.availability_fee_per_tflop_hr,
                "utilization_per_tflop_hr": self.config.utilization_fee_per_tflop_hr,
            },
        }


# ---------------------------------------------------------------------------
# Pipeline planner — the core scheduling algorithm
# ---------------------------------------------------------------------------

class PipelinePlanner:
    """Assigns model layers to compute units proportional to their TFLOPS.

    The key algorithm:
      1. Sort available units by latency (prefer nearby units)
      2. Filter by memory (must fit assigned layers)
      3. Assign layers proportional to TFLOPS
      4. Verify no bottleneck (slowest stage within 2× of fastest)
      5. If bottleneck, rebalance or exclude slow units
    """

    def __init__(self, max_latency_ms: float = 50.0, max_bottleneck_ratio: float = 2.0):
        self.max_latency_ms = max_latency_ms
        self.max_bottleneck_ratio = max_bottleneck_ratio

    def plan(self, model: ModelSpec, units: List[ComputeUnit],
             priority: str = "balanced",
             requested_tier: Optional[SpeedTier] = None) -> Optional[Pipeline]:
        """Create an optimal pipeline for the given model and available units.

        Units are filtered by speed tier compatibility — a 4090 will never
        pipeline with a laptop CPU, preventing bottleneck disasters.
        """

        if not units:
            return None

        # Step 1: Filter units by status and minimum capability
        available = [u for u in units if u.is_alive and u.status == UnitStatus.ONLINE]
        if not available:
            log.warning("No available compute units")
            return None

        # Step 2: Sort by TFLOPS (descending) — prefer fast units
        available.sort(key=lambda u: u.tflops, reverse=True)

        # Step 2.5: Filter by speed tier compatibility
        # If user requested a specific tier, use only that tier's compatible set
        # Otherwise, use the fastest available unit's tier
        if requested_tier:
            anchor_tier = requested_tier
        else:
            anchor_tier = available[0].speed_tier

        compatible = COMPATIBLE_TIERS.get(anchor_tier, {anchor_tier})
        tier_filtered = [u for u in available if u.speed_tier in compatible]

        if not tier_filtered:
            log.warning(f"No units available in tier {anchor_tier.value} "
                        f"(compatible: {[t.value for t in compatible]})")
            # Fall back to any available unit
            tier_filtered = available

        log.info(f"Pipeline tier: {anchor_tier.value} — "
                 f"{len(tier_filtered)} compatible units "
                 f"({sum(u.tflops for u in tier_filtered):.0f} TFLOPS)")

        # Step 3: Select units that fit within latency budget
        # Start with the fastest unit, add nearby units
        selected = [tier_filtered[0]]
        for unit in tier_filtered[1:]:
            # Check latency to all selected units
            max_lat = max(
                (unit.latency_ms.get(s.unit_id, 999) for s in selected),
                default=0
            )
            if max_lat <= self.max_latency_ms or priority == "cost":
                selected.append(unit)

        # Step 4: Check total memory
        total_memory = sum(u.available_memory_gb for u in selected)
        if total_memory < model.min_memory_gb:
            log.warning(f"Insufficient memory: {total_memory:.1f}GB < {model.min_memory_gb:.1f}GB")
            # Try adding more units even if latency is higher
            for unit in available:
                if unit not in selected:
                    selected.append(unit)
                    total_memory += unit.available_memory_gb
                    if total_memory >= model.min_memory_gb:
                        break
            if total_memory < model.min_memory_gb:
                return None

        # Step 5: Assign layers proportional to TFLOPS
        total_tflops = sum(u.tflops for u in selected)
        stages = []
        layer_cursor = 0

        for i, unit in enumerate(selected):
            fraction = unit.tflops / total_tflops
            n_layers = max(1, round(model.num_layers * fraction))

            # Last unit gets remaining layers
            if i == len(selected) - 1:
                n_layers = model.num_layers - layer_cursor
            else:
                n_layers = min(n_layers, model.num_layers - layer_cursor)

            if n_layers <= 0:
                continue

            # Estimate time per token for this stage
            est_time = n_layers * model.flops_per_token / unit.tflops * 1000  # ms

            # Check memory: each layer needs ~(param_count / num_layers) memory
            mem_per_layer = model.min_memory_gb / model.num_layers
            mem_needed = n_layers * mem_per_layer
            if mem_needed > unit.available_memory_gb:
                # Reduce layers to fit memory
                n_layers = int(unit.available_memory_gb / mem_per_layer)
                if n_layers <= 0:
                    continue
                est_time = n_layers * model.flops_per_token / unit.tflops * 1000

            stage = PipelineStage(
                unit_id=unit.unit_id,
                layer_start=layer_cursor,
                layer_end=layer_cursor + n_layers,
                tflops=unit.tflops,
                est_time_per_token_ms=est_time,
            )
            stages.append(stage)
            layer_cursor += n_layers

            if layer_cursor >= model.num_layers:
                break

        if layer_cursor < model.num_layers:
            log.warning(f"Could not assign all layers: {layer_cursor}/{model.num_layers}")
            return None

        # Step 6: Check for bottleneck
        times = [s.est_time_per_token_ms for s in stages]
        if max(times) / max(min(times), 0.001) > self.max_bottleneck_ratio:
            # Rebalance: take layers from slow stage, give to fast stage
            stages = self._rebalance(stages, model)

        pipeline = Pipeline(
            pipeline_id=str(uuid.uuid4())[:8],
            model_name=model.name,
            stages=stages,
            total_tflops=total_tflops,
        )

        log.info(f"Pipeline {pipeline.pipeline_id}: {len(stages)} stages, "
                 f"{total_tflops:.1f} TFLOPS, "
                 f"est {sum(times):.1f}ms/token")

        return pipeline

    def _rebalance(self, stages: List[PipelineStage], model: ModelSpec) -> List[PipelineStage]:
        """Move layers from slow stages to fast stages to reduce bottleneck."""
        for _ in range(10):  # max iterations
            times = [(s.est_time_per_token_ms, i) for i, s in enumerate(stages)]
            slowest_time, slowest_idx = max(times)
            fastest_time, fastest_idx = min(times)

            if slowest_time / max(fastest_time, 0.001) <= self.max_bottleneck_ratio:
                break

            slow = stages[slowest_idx]
            fast = stages[fastest_idx]
            n_slow_layers = slow.layer_end - slow.layer_start
            n_fast_layers = fast.layer_end - fast.layer_start

            if n_slow_layers <= 1:
                break  # can't reduce further

            # Move 1 layer from slow to fast
            # Only works if they're adjacent in the pipeline
            if slowest_idx == fastest_idx + 1:
                # Fast is before slow: fast takes one more layer
                stages[fastest_idx] = PipelineStage(
                    fast.unit_id, fast.layer_start, fast.layer_end + 1,
                    fast.tflops,
                    (n_fast_layers + 1) * model.flops_per_token / fast.tflops * 1000
                )
                stages[slowest_idx] = PipelineStage(
                    slow.unit_id, slow.layer_start + 1, slow.layer_end,
                    slow.tflops,
                    (n_slow_layers - 1) * model.flops_per_token / slow.tflops * 1000
                )
            elif slowest_idx + 1 == fastest_idx:
                # Slow is before fast
                stages[fastest_idx] = PipelineStage(
                    fast.unit_id, fast.layer_start - 1, fast.layer_end,
                    fast.tflops,
                    (n_fast_layers + 1) * model.flops_per_token / fast.tflops * 1000
                )
                stages[slowest_idx] = PipelineStage(
                    slow.unit_id, slow.layer_start, slow.layer_end - 1,
                    slow.tflops,
                    (n_slow_layers - 1) * model.flops_per_token / slow.tflops * 1000
                )
            else:
                break  # non-adjacent, can't rebalance simply

        return stages


# ---------------------------------------------------------------------------
# Health monitor — detect failures, trigger reassignment
# ---------------------------------------------------------------------------

class HealthMonitor:
    """Monitors compute unit health and triggers failover."""

    def __init__(self, heartbeat_timeout: float = 30.0, max_errors: int = 3):
        self.heartbeat_timeout = heartbeat_timeout
        self.max_errors = max_errors

    def check_unit(self, unit: ComputeUnit) -> UnitStatus:
        """Check if a unit is healthy."""
        if time.time() - unit.last_heartbeat > self.heartbeat_timeout:
            return UnitStatus.OFFLINE
        if unit.errors >= self.max_errors:
            return UnitStatus.DRAINING
        return unit.status

    def find_dead_units(self, units: Dict[str, ComputeUnit]) -> List[str]:
        """Return IDs of units that have gone offline."""
        dead = []
        for uid, unit in units.items():
            if not unit.is_alive and unit.status != UnitStatus.OFFLINE:
                dead.append(uid)
        return dead


# ---------------------------------------------------------------------------
# Metering — track compute usage for billing
# ---------------------------------------------------------------------------

class MeteringService:
    """Tracks TFLOP-hours consumed and availability for billing.

    Records two types of events:
      1. Availability: unit was online for X hours (→ availability fee)
      2. Utilization: unit delivered X TFLOP-hours (→ utilization fee)
    """

    def __init__(self, pricing: PricingEngine):
        self.pricing = pricing
        self.records: List[MeteringRecord] = []
        self.unit_totals: Dict[str, float] = defaultdict(float)

    def record_compute(self, unit_id: str, tflops_delivered: float,
                       duration_seconds: float, memory_gb: float = 0,
                       unit_tflops: float = 0, tier: str = "bronze"):
        """Record actual compute delivery (utilization)."""
        tflop_hours = tflops_delivered * (duration_seconds / 3600.0)
        now = time.time()
        self.records.append(MeteringRecord(
            unit_id=unit_id,
            interval_start=now - duration_seconds,
            interval_end=now,
            tflops_delivered=tflops_delivered,
            memory_gb_used=memory_gb,
            tflop_hours=tflop_hours,
        ))
        self.unit_totals[unit_id] += tflop_hours
        # Record in pricing engine
        self.pricing.record_utilization(unit_id, tflop_hours, tier)

    def record_availability(self, unit_id: str, unit_tflops: float,
                            duration_seconds: float, tier: str = "bronze"):
        """Record time a unit was online (availability)."""
        hours = duration_seconds / 3600.0
        self.pricing.record_availability(unit_id, unit_tflops, hours, tier)

    def get_provider_earnings(self, unit_id: str) -> Dict:
        """Full earnings breakdown for a provider."""
        return self.pricing.get_earnings(unit_id)

    def get_user_cost(self, tflop_hours: float, priority: str = "balanced") -> float:
        """What a user pays for consumed compute."""
        return tflop_hours * self.pricing.price_per_tflop_hour(priority)

    def summary(self) -> Dict:
        total_tflop_hours = sum(self.unit_totals.values())
        total_earnings = sum(
            e.total_earned for e in self.pricing.provider_earnings.values())
        return {
            "total_tflop_hours": round(total_tflop_hours, 2),
            "total_records": len(self.records),
            "providers": len(self.pricing.provider_earnings),
            "total_provider_earnings": round(total_earnings, 4),
        }


# ---------------------------------------------------------------------------
# The Orchestrator — ties everything together
# ---------------------------------------------------------------------------

class Orchestrator:
    """The central coordination service for the compute fabric.

    This is the product. Everything else is plumbing.
    """

    def __init__(self):
        self.units: Dict[str, ComputeUnit] = {}
        self.pipelines: Dict[str, Pipeline] = {}
        self.requests: Dict[str, InferenceRequest] = {}
        self.planner = PipelinePlanner()
        self.health = HealthMonitor()
        self.pricing = PricingEngine()
        self.metering = MeteringService(self.pricing)
        self._lock = asyncio.Lock() if asyncio else None

    # ── Unit management ──

    def register_unit(self, unit: ComputeUnit) -> str:
        """Register a new compute unit."""
        unit.last_heartbeat = time.time()
        unit.speed_tier = classify_speed_tier(unit.tflops)
        self.units[unit.unit_id] = unit
        log.info(f"Registered {unit.device_type.value} unit {unit.unit_id}: "
                 f"{unit.tflops:.1f} TFLOPS, {unit.memory_gb:.1f}GB, "
                 f"Tier {unit.speed_tier.value} ({unit.address})")
        return unit.unit_id

    def heartbeat(self, unit_id: str, utilization: float = 0.0,
                  tflops_delivered: float = 0.0, memory_used_gb: float = 0.0) -> Dict:
        """Process heartbeat from a compute unit."""
        if unit_id not in self.units:
            return {"error": "unknown unit"}

        unit = self.units[unit_id]
        dt = time.time() - unit.last_heartbeat
        unit.last_heartbeat = time.time()
        unit.utilization = utilization
        unit.memory_used_gb = memory_used_gb

        # Record metering: availability (always) + utilization (when busy)
        tier = self.pricing.get_tier(unit.reputation_score * 100)
        if dt > 0:
            self.metering.record_availability(unit_id, unit.tflops, dt, tier)
        if tflops_delivered > 0 and dt > 0:
            self.metering.record_compute(
                unit_id, tflops_delivered, dt, memory_used_gb, unit.tflops, tier)
            unit.session_tflop_hours += tflops_delivered * (dt / 3600.0)
            unit.total_tflop_hours += tflops_delivered * (dt / 3600.0)

        return {
            "status": "ok",
            "assigned_layers": unit.assigned_layers,
            "model": unit.model_loaded,
        }

    def deregister_unit(self, unit_id: str):
        """Remove a compute unit."""
        if unit_id in self.units:
            unit = self.units[unit_id]
            unit.status = UnitStatus.OFFLINE
            log.info(f"Deregistered unit {unit_id} "
                     f"(delivered {unit.session_tflop_hours:.2f} TFLOP-hours)")
            # Trigger pipeline repair if this unit was in a pipeline
            self._repair_pipelines(unit_id)
            del self.units[unit_id]

    def update_latency(self, unit_id: str, latencies: Dict[str, float]):
        """Update measured latencies from a unit to its peers."""
        if unit_id in self.units:
            self.units[unit_id].latency_ms = latencies

    # ── Pipeline management ──

    def create_pipeline(self, model_name: str,
                        priority: str = "balanced") -> Optional[Pipeline]:
        """Create an inference pipeline for a model."""
        if model_name not in MODEL_REGISTRY:
            log.error(f"Unknown model: {model_name}")
            return None

        model = MODEL_REGISTRY[model_name]
        available = [u for u in self.units.values()
                     if u.is_alive and u.status == UnitStatus.ONLINE]

        pipeline = self.planner.plan(model, available, priority)
        if pipeline:
            self.pipelines[pipeline.pipeline_id] = pipeline
            # Mark units as assigned
            for stage in pipeline.stages:
                unit = self.units[stage.unit_id]
                unit.assigned_layers = list(range(stage.layer_start, stage.layer_end))
                unit.model_loaded = model_name
                unit.status = UnitStatus.BUSY
            log.info(f"Created pipeline {pipeline.pipeline_id} for {model_name}")
        return pipeline

    def _repair_pipelines(self, failed_unit_id: str):
        """Repair pipelines affected by a unit going offline."""
        for pid, pipeline in list(self.pipelines.items()):
            affected = [s for s in pipeline.stages if s.unit_id == failed_unit_id]
            if not affected:
                continue

            log.warning(f"Pipeline {pid} lost unit {failed_unit_id}, attempting repair")

            # Find replacement unit
            model = MODEL_REGISTRY[pipeline.model_name]
            available = [u for u in self.units.values()
                         if u.is_alive and u.status == UnitStatus.ONLINE
                         and u.unit_id != failed_unit_id]

            if not available:
                log.error(f"Pipeline {pid}: no replacement units available")
                pipeline.status = "degraded"
                continue

            # Pick best replacement (highest TFLOPS that fits)
            for stage in affected:
                n_layers = stage.layer_end - stage.layer_start
                mem_needed = n_layers * (model.min_memory_gb / model.num_layers)

                candidates = [u for u in available
                              if u.available_memory_gb >= mem_needed]
                if candidates:
                    replacement = max(candidates, key=lambda u: u.tflops)
                    stage.unit_id = replacement.unit_id
                    stage.tflops = replacement.tflops
                    stage.est_time_per_token_ms = (
                        n_layers * model.flops_per_token / replacement.tflops * 1000
                    )
                    replacement.assigned_layers = list(range(stage.layer_start, stage.layer_end))
                    replacement.model_loaded = pipeline.model_name
                    replacement.status = UnitStatus.BUSY
                    log.info(f"Pipeline {pid}: replaced with unit {replacement.unit_id}")
                else:
                    log.error(f"Pipeline {pid}: no unit with enough memory for {n_layers} layers")
                    pipeline.status = "degraded"

    # ── Inference routing ──

    def submit_request(self, model_name: str, prompt: str,
                       max_tokens: int = 256, priority: str = "balanced") -> InferenceRequest:
        """Submit an inference request."""
        # Find or create a pipeline
        pipeline = None
        for p in self.pipelines.values():
            if p.model_name == model_name and p.status == "active":
                pipeline = p
                break

        if pipeline is None:
            pipeline = self.create_pipeline(model_name, priority)

        req = InferenceRequest(
            request_id=str(uuid.uuid4())[:8],
            model_name=model_name,
            prompt=prompt,
            max_tokens=max_tokens,
            priority=priority,
            pipeline_id=pipeline.pipeline_id if pipeline else None,
            start_time=time.time(),
        )
        self.requests[req.request_id] = req

        if pipeline:
            req.status = "running"
            log.info(f"Request {req.request_id}: routed to pipeline {pipeline.pipeline_id}")
        else:
            req.status = "queued"
            log.warning(f"Request {req.request_id}: no pipeline available, queued")

        return req

    # ── Health check loop ──

    def health_check(self) -> Dict:
        """Run health checks on all units and repair pipelines."""
        dead = self.health.find_dead_units(self.units)
        for uid in dead:
            log.warning(f"Unit {uid} is dead (no heartbeat)")
            self.units[uid].status = UnitStatus.OFFLINE
            self._repair_pipelines(uid)

        # Update pricing based on utilization
        total_available = sum(u.tflops for u in self.units.values() if u.is_alive)
        total_busy = sum(u.tflops for u in self.units.values()
                         if u.status == UnitStatus.BUSY)
        self.pricing.update_demand(total_available, total_busy)

        return {
            "units_online": sum(1 for u in self.units.values() if u.is_alive),
            "units_offline": sum(1 for u in self.units.values() if not u.is_alive),
            "total_tflops": total_available,
            "busy_tflops": total_busy,
            "active_pipelines": sum(1 for p in self.pipelines.values() if p.status == "active"),
            "price_per_tflop_hr": self.pricing.price_per_tflop_hour(),
        }

    # ── Status and reporting ──

    def status(self) -> Dict:
        """Full system status."""
        units_by_type = defaultdict(int)
        tflops_by_type = defaultdict(float)
        units_by_tier = defaultdict(int)
        tflops_by_tier = defaultdict(float)
        for u in self.units.values():
            if u.is_alive:
                units_by_type[u.device_type.value] += 1
                tflops_by_type[u.device_type.value] += u.tflops
                units_by_tier[u.speed_tier.value] += 1
                tflops_by_tier[u.speed_tier.value] += u.tflops

        return {
            "units": {
                "total": len(self.units),
                "online": sum(1 for u in self.units.values() if u.is_alive),
                "by_type": dict(units_by_type),
                "by_tier": dict(units_by_tier),
            },
            "tflops": {
                "total": sum(u.tflops for u in self.units.values() if u.is_alive),
                "by_type": dict(tflops_by_type),
                "by_tier": dict(tflops_by_tier),
            },
            "pipelines": {
                "active": sum(1 for p in self.pipelines.values() if p.status == "active"),
                "total": len(self.pipelines),
            },
            "pricing": {
                "per_tflop_hour": self.pricing.price_per_tflop_hour(),
                "demand_multiplier": self.pricing.demand_multiplier,
            },
            "metering": self.metering.summary(),
        }

    def print_status(self):
        """Pretty-print system status."""
        s = self.status()
        print(f"\n{'='*60}")
        print(f"  COMPUTE FABRIC STATUS")
        print(f"{'='*60}")
        print(f"  Units: {s['units']['online']}/{s['units']['total']} online")
        for dtype, count in s['units']['by_type'].items():
            tflops = s['tflops']['by_type'].get(dtype, 0)
            print(f"    {dtype}: {count} units, {tflops:.1f} TFLOPS")
        print(f"  Total TFLOPS: {s['tflops']['total']:.1f}")
        tier_names = {"A": "Datacenter", "B": "Prosumer", "C": "Consumer", "D": "CPU/Batch"}
        if s['units'].get('by_tier'):
            print(f"  Speed Tiers:")
            for tier in ["A", "B", "C", "D"]:
                count = s['units']['by_tier'].get(tier, 0)
                tflops = s['tflops']['by_tier'].get(tier, 0)
                if count > 0:
                    print(f"    Tier {tier} ({tier_names[tier]}): "
                          f"{count} units, {tflops:.1f} TFLOPS")
        print(f"  Pipelines: {s['pipelines']['active']} active")
        print(f"  Price: ${s['pricing']['per_tflop_hour']:.4f}/TFLOP-hr "
              f"(demand: {s['pricing']['demand_multiplier']:.2f}×)")
        if s['metering']['total_tflop_hours'] > 0:
            print(f"  Compute delivered: {s['metering']['total_tflop_hours']:.2f} TFLOP-hrs")
        print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Simulation — test the orchestrator without real GPUs
# ---------------------------------------------------------------------------

def simulate():
    """Simulate a distributed compute fabric with various device types."""
    orch = Orchestrator()

    print("="*60)
    print("  COMPUTE FABRIC SIMULATION")
    print("="*60)

    # Register diverse compute units
    units_spec = [
        ("gpu-4090-a",  DeviceType.CUDA, 83.0, 24.0, "us-west", "192.168.1.10:50051"),
        ("gpu-4090-b",  DeviceType.CUDA, 83.0, 24.0, "us-west", "192.168.1.11:50051"),
        ("gpu-3060",    DeviceType.CUDA, 13.0, 12.0, "us-west", "192.168.1.12:50051"),
        ("mac-m2",      DeviceType.MPS,   7.0, 16.0, "us-west", "192.168.1.20:50051"),
        ("cpu-server",  DeviceType.CPU,   3.0, 64.0, "us-west", "192.168.1.30:50051"),
        ("cpu-desktop", DeviceType.CPU,   1.5, 32.0, "us-east", "10.0.0.5:50051"),
        ("gpu-3090-eu", DeviceType.CUDA, 36.0, 24.0, "eu-west", "10.0.1.10:50051"),
    ]

    for uid, dtype, tflops, mem, region, addr in units_spec:
        unit = ComputeUnit(
            unit_id=uid, device_type=dtype, tflops=tflops,
            memory_gb=mem, address=addr, region=region,
        )
        orch.register_unit(unit)

    # Set latencies (ms) — nearby units have low latency
    latency_matrix = {
        "gpu-4090-a":  {"gpu-4090-b": 0.5, "gpu-3060": 1.0, "mac-m2": 2.0, "cpu-server": 1.5, "cpu-desktop": 25.0, "gpu-3090-eu": 80.0},
        "gpu-4090-b":  {"gpu-4090-a": 0.5, "gpu-3060": 1.0, "mac-m2": 2.0, "cpu-server": 1.5, "cpu-desktop": 25.0, "gpu-3090-eu": 80.0},
        "gpu-3060":    {"gpu-4090-a": 1.0, "gpu-4090-b": 1.0, "mac-m2": 2.5, "cpu-server": 2.0, "cpu-desktop": 25.0, "gpu-3090-eu": 80.0},
        "mac-m2":      {"gpu-4090-a": 2.0, "gpu-4090-b": 2.0, "gpu-3060": 2.5, "cpu-server": 3.0, "cpu-desktop": 25.0, "gpu-3090-eu": 85.0},
        "cpu-server":  {"gpu-4090-a": 1.5, "gpu-4090-b": 1.5, "gpu-3060": 2.0, "mac-m2": 3.0, "cpu-desktop": 25.0, "gpu-3090-eu": 80.0},
        "cpu-desktop": {"gpu-4090-a": 25.0, "gpu-4090-b": 25.0, "gpu-3060": 25.0, "mac-m2": 25.0, "cpu-server": 25.0, "gpu-3090-eu": 60.0},
        "gpu-3090-eu": {"gpu-4090-a": 80.0, "gpu-4090-b": 80.0, "gpu-3060": 80.0, "mac-m2": 85.0, "cpu-server": 80.0, "cpu-desktop": 60.0},
    }
    for uid, lats in latency_matrix.items():
        orch.update_latency(uid, lats)

    orch.print_status()

    # Test 1: Create pipeline for LLaMA-7B (small, fits on one GPU)
    print("\n--- Test 1: LLaMA-7B-Q4 pipeline ---")
    p1 = orch.create_pipeline("llama-7b-q4", priority="speed")
    if p1:
        print(f"  Pipeline {p1.pipeline_id}: {len(p1.stages)} stages")
        for s in p1.stages:
            unit = orch.units[s.unit_id]
            print(f"    {s.unit_id} ({unit.device_type.value}, {s.tflops:.1f} TFLOPS): "
                  f"layers {s.layer_start}-{s.layer_end-1} "
                  f"({s.est_time_per_token_ms:.2f}ms/token)")
        total_time = sum(s.est_time_per_token_ms for s in p1.stages)
        print(f"  Total: {total_time:.2f}ms/token = {1000/total_time:.0f} tokens/sec")

    # Reset units
    for u in orch.units.values():
        u.status = UnitStatus.ONLINE
        u.assigned_layers = []
        u.model_loaded = ""

    # Test 2: Create pipeline for LLaMA-70B (needs multiple GPUs + CPU)
    print("\n--- Test 2: LLaMA-70B-Q4 pipeline ---")
    p2 = orch.create_pipeline("llama-70b-q4", priority="balanced")
    if p2:
        print(f"  Pipeline {p2.pipeline_id}: {len(p2.stages)} stages")
        for s in p2.stages:
            unit = orch.units[s.unit_id]
            print(f"    {s.unit_id} ({unit.device_type.value}, {s.tflops:.1f} TFLOPS): "
                  f"layers {s.layer_start}-{s.layer_end-1} "
                  f"({s.est_time_per_token_ms:.2f}ms/token)")
        total_time = sum(s.est_time_per_token_ms for s in p2.stages)
        bottleneck = max(s.est_time_per_token_ms for s in p2.stages)
        print(f"  Pipeline latency: {total_time:.2f}ms/token")
        print(f"  Bottleneck stage: {bottleneck:.2f}ms")
        print(f"  Throughput (pipelined): {1000/bottleneck:.0f} tokens/sec")
    else:
        print("  Could not create pipeline (insufficient resources)")

    # Test 3: Simulate unit failure
    if p2:
        print("\n--- Test 3: Simulate gpu-3060 failure ---")
        orch.deregister_unit("gpu-3060")
        # Check pipeline health
        health = orch.health_check()
        print(f"  After failure: {health['units_online']} units online, "
              f"{health['total_tflops']:.1f} TFLOPS")
        if p2.pipeline_id in orch.pipelines:
            p2_repaired = orch.pipelines[p2.pipeline_id]
            print(f"  Pipeline status: {p2_repaired.status}")
            for s in p2_repaired.stages:
                print(f"    {s.unit_id}: layers {s.layer_start}-{s.layer_end-1}")

    # Test 4: Cost estimation
    print("\n--- Test 4: Cost estimation ---")
    for priority in ["cost", "balanced", "speed"]:
        cost = orch.pricing.estimate_cost(
            tflops_needed=50, duration_hours=1.0, priority=priority)
        print(f"  {priority:>10s}: ${cost:.2f}/hr for 50 TFLOPS")

    # Test 5: Submit inference request
    print("\n--- Test 5: Inference request ---")
    # Re-register the failed unit
    orch.register_unit(ComputeUnit(
        unit_id="gpu-3060-new", device_type=DeviceType.CUDA,
        tflops=13.0, memory_gb=12.0, address="192.168.1.13:50051",
        region="us-west",
    ))
    req = orch.submit_request("llama-7b-q4", "What is the meaning of life?")
    print(f"  Request {req.request_id}: status={req.status}, "
          f"pipeline={req.pipeline_id}")

    # Final status
    orch.print_status()

    # Metering: simulate 1 hour of operation
    print("\n--- Simulate 1 hour of operation ---")
    utilization_rates = {
        "gpu-4090-a": 0.9,   # busy 90% of the time
        "gpu-4090-b": 0.7,   # busy 70%
        "gpu-3060-new": 0.5, # busy 50%
        "cpu-server": 0.2,   # busy 20%
    }

    for uid, util in utilization_rates.items():
        if uid in orch.units:
            u = orch.units[uid]
            tier = orch.pricing.get_tier(95)  # assume gold tier
            # Record 1 hour of availability (always paid)
            orch.metering.record_availability(uid, u.tflops, 3600, tier)
            # Record utilization (only when busy)
            orch.metering.record_compute(
                uid, u.tflops * util, 3600, 0, u.tflops, tier)

    print(f"\n  {'Provider':>15s} {'TFLOPS':>7s} {'Util%':>6s} {'Avail$':>8s} "
          f"{'Util$':>8s} {'Total$':>8s}")
    print(f"  {'─'*56}")
    for uid, util in utilization_rates.items():
        e = orch.metering.get_provider_earnings(uid)
        u = orch.units.get(uid)
        tflops = u.tflops if u else 0
        print(f"  {uid:>15s} {tflops:>7.1f} {util*100:>5.0f}% "
              f"${e['availability_earned']:>7.4f} "
              f"${e['utilization_earned']:>7.4f} "
              f"${e['total_earned']:>7.4f}")

    total = orch.metering.summary()
    print(f"\n  Total provider earnings: ${total['total_provider_earnings']:.4f}")

    # Show network economics
    print("\n--- Network economics (hourly) ---")
    # Simulate some busy units for the economics calculation
    for uid, util in utilization_rates.items():
        if uid in orch.units and util > 0.5:
            orch.units[uid].status = UnitStatus.BUSY
    econ = orch.pricing.network_economics(orch.units)
    print(f"  Network: {econ['total_tflops']} TFLOPS, "
          f"{econ['utilization']}% utilized")
    print(f"  User revenue/hr:       ${econ['hourly']['user_revenue']:.2f}")
    print(f"  Provider avail cost/hr: ${econ['hourly']['provider_availability_cost']:.4f}")
    print(f"  Provider util cost/hr:  ${econ['hourly']['provider_utilization_cost']:.2f}")
    print(f"  Platform margin/hr:    ${econ['hourly']['platform_margin']:.2f}")
    print(f"  User prices: spot=${econ['user_price_per_tflop_hr']['spot']:.4f} "
          f"ondemand=${econ['user_price_per_tflop_hr']['ondemand']:.4f} "
          f"priority=${econ['user_price_per_tflop_hr']['priority']:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    simulate()
