from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import joblib
import numpy as np
from fastapi import File, FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("gnb-sim")

UE_IDS = ["UE_1", "UE_2", "UE_3"]
SINR_MIN = -10.0
SINR_MAX = 30.0
TARGET_BLER = 0.1
DL_LAYERS = 2
UL_LAYERS = 1
DEFAULT_TICK_INTERVAL = 0.1  # 100 ms

# NR-like MCS table (index, modulation order Qm, code rate, spectral efficiency)
MCS_TABLE = [
    (0, 2, 120 / 1024),
    (1, 2, 157 / 1024),
    (2, 2, 193 / 1024),
    (3, 2, 251 / 1024),
    (4, 2, 308 / 1024),
    (5, 2, 379 / 1024),
    (6, 2, 449 / 1024),
    (7, 2, 526 / 1024),
    (8, 2, 602 / 1024),
    (9, 2, 679 / 1024),
    (10, 4, 340 / 1024),
    (11, 4, 378 / 1024),
    (12, 4, 434 / 1024),
    (13, 4, 490 / 1024),
    (14, 4, 553 / 1024),
    (15, 4, 616 / 1024),
    (16, 4, 658 / 1024),
    (17, 6, 438 / 1024),
    (18, 6, 466 / 1024),
    (19, 6, 517 / 1024),
    (20, 6, 567 / 1024),
    (21, 6, 616 / 1024),
    (22, 6, 666 / 1024),
    (23, 6, 719 / 1024),
    (24, 6, 772 / 1024),
    (25, 6, 822 / 1024),
    (26, 6, 873 / 1024),
    (27, 6, 910 / 1024),
    (28, 8, 948 / 1024),
]

# CQI mapping thresholds (SINR dB -> CQI index)
CQI_THRESHOLDS = [
    -10,
    -7,
    -5,
    -3,
    -1,
    1,
    2.5,
    4,
    6,
    8,
    10,
    12,
    14,
    16,
    18,
    22,
]


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def sinr_to_cqi(sinr: float) -> int:
    """Map SINR (dB) to CQI index."""
    for idx, threshold in enumerate(CQI_THRESHOLDS):
        if sinr < threshold:
            return max(0, idx - 1)
    return 15


def cqi_to_mcs(cqi: int) -> int:
    """Simple CQI->MCS map (clamped)."""
    return max(0, min(28, cqi + 2))


def throughput_mbps(mcs_idx: int, layers: int, harq_ack: int) -> float:
    """Compute throughput per TTI in Mbps."""
    _, qm, code_rate = MCS_TABLE[mcs_idx]
    n_prb = 106
    n_sc = 12
    n_sym = 10
    bits = n_prb * n_sc * n_sym * qm * code_rate * layers
    return harq_ack * bits / 1e6


def logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def parse_bool(value: Any) -> bool:
    """Convert truthy strings or ints to bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------


@dataclass
class SimulationParameters:
    training_window: int = 300
    inference_window: int = 200
    tick_interval: float = DEFAULT_TICK_INTERVAL
    ml_gain_offset: int = 2
    olla_step_up: float = 0.08
    olla_step_down: float = 0.02
    snapshot_depth: int = 2000
    auto_training: bool = True

    @property
    def cycle_length(self) -> int:
        return self.training_window + self.inference_window


@dataclass
class UEState:
    ue_id: str
    ml_enabled: bool = True
    sinr: float = 0.0
    olla: float = 0.0
    harq_ack_count: int = 0
    harq_total: int = 0
    sinr_volatility: float = 1.5

    def reset(self) -> None:
        self.sinr = random.uniform(-2.0, 12.0)
        self.olla = 0.0
        self.harq_ack_count = 0
        self.harq_total = 0


class ParamUpdate(BaseModel):
    training_window: Optional[int] = Field(None, gt=0, description="Training phase length (TTIs)")
    inference_window: Optional[int] = Field(None, gt=0, description="Inference phase length (TTIs)")
    tick_interval: Optional[float] = Field(None, gt=0, description="Loop period in seconds")
    olla_step_up: Optional[float] = Field(None, gt=0)
    olla_step_down: Optional[float] = Field(None, gt=0)
    ml_gain_offset: Optional[int] = Field(None, ge=0, le=10)
    snapshot_depth: Optional[int] = Field(None, gt=100, le=10000)
    auto_training: Optional[bool] = Field(None, description="Enable or disable cyclic auto-training")


@dataclass
class TrainingJob:
    status: str = "idle"
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    samples: int = 0
    message: str = "Waiting for training data"
    params: Dict[str, Any] = field(default_factory=dict)
    job_source: str = "idle"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "samples": self.samples,
            "message": self.message,
            "params": self.params,
            "job_source": self.job_source,
        }


# -----------------------------------------------------------------------------
# ML Model
# -----------------------------------------------------------------------------


class LogisticAckModel:
    """Persisted scikit-learn logistic regression for HARQ ACK probability."""

    def __init__(self, artifact_dir: Path, max_iter: int = 1000) -> None:
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.max_iter = max_iter
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_path = self.artifact_dir / "ack_model.joblib"
        self._load_artifact()

    def ready(self) -> bool:
        return self.model is not None and self.scaler is not None

    def fit(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        X, y = self._build_dataset(samples)
        if X.size == 0:
            self.model = None
            self.scaler = None
            return {"trained": False, "reason": "no samples", "samples": 0}
        if len(X) < 50:
            return {"trained": False, "reason": "insufficient samples (<50)", "samples": int(len(X))}

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=self.max_iter, solver="lbfgs")
        model.fit(X_scaled, y)
        probs = model.predict_proba(X_scaled)[:, 1]
        preds = model.predict(X_scaled)
        eps = 1e-9
        loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
        accuracy = float(np.mean(preds == y))

        self.model = model
        self.scaler = scaler
        self._persist()
        return {
            "trained": True,
            "samples": int(len(X)),
            "loss": float(loss),
            "accuracy": accuracy,
            "artifact": str(self.artifact_path),
        }

    def predict_ack(self, sinr: float, cqi: float, mcs: float, olla: float) -> Optional[float]:
        if not self.ready():
            return None
        vector = np.array([[sinr, cqi, mcs, olla]])
        vector_scaled = self.scaler.transform(vector)
        prob = self.model.predict_proba(vector_scaled)[0][1]
        return float(prob)

    def _build_dataset(self, samples: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        rows: List[List[float]] = []
        labels: List[float] = []
        for sample in samples:
            ack = sample.get("harq_ack")
            if ack is None:
                continue
            rows.append(
                [
                    sample.get("sinr", 0.0),
                    sample.get("cqi", 0.0),
                    sample.get("mcs_used", sample.get("mcs_baseline", 0.0)),
                    sample.get("olla", 0.0),
                ]
            )
            labels.append(float(ack))
        if not rows:
            return np.empty((0, 4)), np.empty((0,))
        return np.array(rows, dtype=float), np.array(labels, dtype=float)

    def _persist(self) -> None:
        payload = {"model": self.model, "scaler": self.scaler}
        joblib.dump(payload, self.artifact_path)

    def _load_artifact(self) -> None:
        if not self.artifact_path.exists():
            return
        try:
            payload = joblib.load(self.artifact_path)
            self.model = payload.get("model")
            self.scaler = payload.get("scaler")
            logger.info("Loaded persisted ACK model from %s", self.artifact_path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to load ACK model artifact: %s", exc)


# -----------------------------------------------------------------------------
# WebSocket manager
# -----------------------------------------------------------------------------


class WebSocketManager:
    def __init__(self) -> None:
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("🟢 WebSocket connected (UE_1, UE_2, UE_3 streaming)")

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, frames: List[Dict[str, Any]]) -> None:
        if not self.active_connections:
            return
        dead: List[WebSocket] = []
        for ws in list(self.active_connections):
            try:
                for frame in frames:
                    await ws.send_json(frame)
            except WebSocketDisconnect:
                dead.append(ws)
            except Exception as exc:  # pragma: no cover
                logger.warning("WebSocket send failed: %s", exc)
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


# -----------------------------------------------------------------------------
# Simulation Engine
# -----------------------------------------------------------------------------


class SimulationEngine:
    def __init__(self, ue_ids: List[str], manager: WebSocketManager) -> None:
        self.manager = manager
        self.params = SimulationParameters()
        self.tt_counter = 0
        self.running = True
        self.paused = False
        self.lock = asyncio.Lock()

        self.ues: Dict[str, UEState] = {}
        for ue_id in ue_ids:
            state = UEState(
                ue_id=ue_id,
                sinr=random.uniform(-2.0, 12.0),
                sinr_volatility=random.uniform(0.8, 2.0),
            )
            self.ues[ue_id] = state

        self.sample_history: Dict[str, Deque[Dict[str, Any]]] = {
            ue_id: deque(maxlen=self.params.snapshot_depth) for ue_id in ue_ids
        }
        self._log_sample_interval = 50
        self.training_job = TrainingJob()
        self.training_buffer: List[Dict[str, Any]] = []
        self.training_windows_collected: List[List[Dict[str, Any]]] = []
        self.prev_training_active = False
        self.min_training_windows = 2
        self.ack_model = LogisticAckModel(Path("artifacts"))

    async def run(self) -> None:
        """Main simulation loop."""
        logger.info("Starting gNodeB simulation loop")
        while self.running:
            await asyncio.sleep(self.params.tick_interval)
            if self.paused:
                continue
            frames = await self._step()
            await self.manager.broadcast(frames)
            if self.tt_counter % self._log_sample_interval == 0 and frames:
                logger.info("Sample frame %s", json.dumps(frames[0]))

    async def _step(self) -> List[Dict[str, Any]]:
        frames: List[Dict[str, Any]] = []
        auto_payload: Optional[List[Dict[str, Any]]] = None
        async with self.lock:
            self.tt_counter += 1
            timestamp = time.time()
            training_active = self._is_training()

            for ue in self.ues.values():
                ue.sinr = self._next_sinr(ue)
                effective_sinr = ue.sinr + ue.olla
                cqi = sinr_to_cqi(effective_sinr)
                baseline_mcs = cqi_to_mcs(cqi)
                ml_mcs = baseline_mcs
                ml_offset = 0

                if not training_active and ue.ml_enabled:
                    ml_offset = self._select_ml_offset(baseline_mcs, cqi, ue.sinr, ue.olla)
                    ml_mcs = max(0, min(28, baseline_mcs + ml_offset))

                bler_baseline = self._compute_bler(ue.sinr, baseline_mcs)
                harq_ack = 1 if random.random() > bler_baseline else 0
                ue.harq_total += 1
                ue.harq_ack_count += harq_ack
                ack_rate = ue.harq_ack_count / ue.harq_total

                if harq_ack:
                    ue.olla = max(-3.0, ue.olla - self.params.olla_step_down)
                else:
                    ue.olla = min(3.0, ue.olla + self.params.olla_step_up)

                throughput_baseline = throughput_mbps(baseline_mcs, DL_LAYERS, harq_ack)
                ml_bler = self._compute_bler(ue.sinr, ml_mcs)
                ml_ack = 1 if random.random() > ml_bler else 0
                throughput_ml = throughput_mbps(ml_mcs, DL_LAYERS, ml_ack)
                gain = (
                    ((throughput_ml - throughput_baseline) / throughput_baseline) * 100.0
                    if throughput_baseline > 0
                    else 0.0
                )

                frame = {
                    "TTI": self.tt_counter,
                    "UE_ID": ue.ue_id,
                    "CQI": cqi,
                    "SINR": round(ue.sinr, 2),
                    "OLLA": round(ue.olla, 3),
                    "HARQ_ACK": harq_ack,
                    "ACK_Rate": round(ack_rate, 3),
                    "MCS_Baseline": baseline_mcs,
                    "MCS_ML": ml_mcs,
                    "ML_Offset": ml_offset,
                    "Throughput_Baseline": round(throughput_baseline, 3),
                    "Throughput_ML": round(throughput_ml, 3),
                    "Gain": round(gain, 2),
                    "TrainingActive": training_active,
                    "ML_Enabled": ue.ml_enabled,
                    "Timestamp": timestamp,
                }
                frames.append(frame)
                self.sample_history[ue.ue_id].append(frame)
                if training_active and self.params.auto_training:
                    self.training_buffer.append(frame)

            if self.params.auto_training:
                # Auto-trigger training when the window flips from training->inference.
                if not self.prev_training_active and training_active:
                    self.training_buffer.clear()
                if self.prev_training_active and not training_active and self.training_buffer:
                    window_payload = list(self.training_buffer)
                    self.training_buffer.clear()
                    if window_payload:
                        self.training_windows_collected.append(window_payload)
                        if len(self.training_windows_collected) >= self.min_training_windows:
                            auto_payload = [
                                sample
                                for window in self.training_windows_collected
                                for sample in window
                            ]
                            self.training_windows_collected.clear()
                        else:
                            remaining = self.min_training_windows - len(self.training_windows_collected)
                            logger.info(
                                "Waiting for %d more training window(s) before auto-training",
                                remaining,
                            )
            self.prev_training_active = training_active

        if auto_payload:
            asyncio.create_task(self._run_auto_training(auto_payload))
        return frames

    def _next_sinr(self, ue: UEState) -> float:
        drift = random.gauss(0, ue.sinr_volatility / 5)
        slow_trend = math.sin(self.tt_counter / 200) * 0.5
        sinr = ue.sinr + drift + slow_trend
        return max(SINR_MIN, min(SINR_MAX, sinr))

    def _compute_bler(self, sinr: float, mcs_idx: int) -> float:
        _, qm, code_rate = MCS_TABLE[mcs_idx]
        spectral_eff = qm * code_rate
        required_sinr = -5 + spectral_eff * 6
        offset = sinr - required_sinr
        shaped = logistic(-offset)
        bler = TARGET_BLER + (shaped - 0.5)
        return max(0.01, min(0.99, bler))

    def _select_ml_offset(self, baseline_mcs: int, cqi: int, sinr: float, olla: float) -> int:
        if not self.ack_model.ready():
            return self.params.ml_gain_offset

        target_ack = 1 - TARGET_BLER
        best_offset = 0
        best_throughput = throughput_mbps(baseline_mcs, DL_LAYERS, 1)
        best_ack = self.ack_model.predict_ack(sinr, cqi, baseline_mcs, olla) or 0.0

        for delta in range(-4, 11):
            candidate_mcs = max(0, min(28, baseline_mcs + delta))
            ack_prob = self.ack_model.predict_ack(sinr, cqi, candidate_mcs, olla)
            if ack_prob is None:
                break
            est_thr = throughput_mbps(candidate_mcs, DL_LAYERS, 1)
            if ack_prob >= target_ack:
                if est_thr > best_throughput or (math.isclose(est_thr, best_throughput) and delta > best_offset):
                    best_throughput = est_thr
                    best_offset = delta
                    best_ack = ack_prob
            elif best_offset == 0 and ack_prob > best_ack:
                best_offset = delta
                best_ack = ack_prob

        return best_offset

    def _is_training(self) -> bool:
        if self.params.cycle_length == 0:
            return True
        cycle_pos = self.tt_counter % self.params.cycle_length
        return cycle_pos < self.params.training_window

    async def toggle_ml(self, ue_id: str) -> bool:
        async with self.lock:
            if ue_id not in self.ues:
                return False
            self.ues[ue_id].ml_enabled = not self.ues[ue_id].ml_enabled
            return True

    async def pause(self) -> None:
        async with self.lock:
            self.paused = True

    async def resume(self) -> None:
        async with self.lock:
            self.paused = False

    async def reset(self) -> None:
        async with self.lock:
            self.tt_counter = 0
            for ue in self.ues.values():
                ue.reset()
            self.sample_history = {
                ue_id: deque(maxlen=self.params.snapshot_depth) for ue_id in self.ues
            }
            self.training_buffer.clear()
            self.prev_training_active = False
            self.training_windows_collected.clear()

    async def update_params(self, new_params: ParamUpdate) -> Dict[str, Any]:
        async with self.lock:
            if new_params.training_window is not None:
                self.params.training_window = new_params.training_window
            if new_params.inference_window is not None:
                self.params.inference_window = new_params.inference_window
            if new_params.tick_interval is not None:
                self.params.tick_interval = new_params.tick_interval
            if new_params.olla_step_up is not None:
                self.params.olla_step_up = new_params.olla_step_up
            if new_params.olla_step_down is not None:
                self.params.olla_step_down = new_params.olla_step_down
            if new_params.ml_gain_offset is not None:
                self.params.ml_gain_offset = new_params.ml_gain_offset
            if new_params.snapshot_depth is not None:
                self.params.snapshot_depth = new_params.snapshot_depth
            if new_params.auto_training is not None:
                self.params.auto_training = new_params.auto_training
                if not self.params.auto_training:
                    self.training_buffer.clear()
                    self.training_windows_collected.clear()

            # Rebuild history buffers if depth changed
            depth = self.params.snapshot_depth
            for ue_id, history in self.sample_history.items():
                new_history = deque(history, maxlen=depth)
                self.sample_history[ue_id] = new_history

            return self.params_dict()

    async def get_snapshot(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        async with self.lock:
            rows: List[Dict[str, Any]] = []
            for history in self.sample_history.values():
                rows.extend(history)
            rows.sort(key=lambda item: item["TTI"], reverse=True)
            if limit:
                rows = rows[:limit]
            rows.reverse()
            return rows

    async def train_from_snapshot(self, rows: List[Dict[str, Any]], source: str = "manual_upload") -> Dict[str, Any]:
        job = TrainingJob(
            status="running",
            started_at=time.time(),
            message="Training job started",
            job_source=source,
        )
        async with self.lock:
            self.training_job = job

        samples = self._prepare_training_rows(rows)
        if not samples:
            job.status = "failed"
            job.completed_at = time.time()
            job.message = "No valid UE samples found in CSV"
            return job.to_dict()

        summary = self._summarize_training(samples)
        await self._simulate_training_delay(len(samples))
        model_metrics = self.ack_model.fit(samples)
        summary["model_metrics"] = model_metrics
        summary["model_ready"] = self.ack_model.ready()
        async with self.lock:
            self.params.ml_gain_offset = summary["recommended_offset"]

        job.status = "completed"
        job.completed_at = time.time()
        job.samples = len(samples)
        metrics_msg = (
            f"model acc {model_metrics.get('accuracy', 0):.2f}"
            if model_metrics.get("trained")
            else model_metrics.get("reason", "model not updated")
        )
        job.message = (
            f"Training finished; ML offset {summary['recommended_offset']} "
            f"and {metrics_msg}"
        )
        job.params = summary
        return job.to_dict()

    def _prepare_training_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for raw in rows:
            ue_id = raw.get("UE_ID")
            if not ue_id or ue_id not in self.ues:
                continue
            try:
                cqi_val = raw.get("CQI", raw.get("cqi"))
                ml_flag = parse_bool(raw.get("ML_Enabled", raw.get("ml_enabled", True)))
                training_flag = parse_bool(raw.get("TrainingActive", raw.get("training", False)))
                sample = {
                    "ue_id": ue_id,
                    "tti": int(float(raw.get("TTI", 0))),
                    "sinr": float(raw.get("SINR", 0.0)),
                    "olla": float(raw.get("OLLA", 0.0)),
                    "harq_ack": int(float(raw.get("HARQ_ACK", 1))),
                    "cqi": int(float(cqi_val if cqi_val is not None else 0)),
                    "throughput_baseline": float(raw.get("Throughput_Baseline", 0.0)),
                    "throughput_ml": float(raw.get("Throughput_ML", 0.0)),
                    "mcs_baseline": int(float(raw.get("MCS_Baseline", 0))),
                    "mcs_ml": int(float(raw.get("MCS_ML", 0))),
                    "training": training_flag,
                    "ml_enabled": ml_flag,
                }
            except (TypeError, ValueError):
                continue
            sample["mcs_used"] = sample["mcs_ml"] if (sample["ml_enabled"] and not sample["training"]) else sample["mcs_baseline"]
            samples.append(sample)
        return samples

    def _summarize_training(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        inference = [sample for sample in samples if not sample["training"]]
        if not inference:
            inference = samples

        delta_values = [sample["mcs_ml"] - sample["mcs_baseline"] for sample in inference]
        gain_values = [
            sample["throughput_ml"] - sample["throughput_baseline"] for sample in inference
        ]
        ack_rate = (
            sum(sample["harq_ack"] for sample in inference) / len(inference)
            if inference
            else 0.0
        )
        avg_delta = sum(delta_values) / len(delta_values) if delta_values else 0.0
        avg_gain = sum(gain_values) / len(gain_values) if gain_values else 0.0
        recommended_offset = self._recommend_offset(avg_delta, avg_gain, ack_rate)

        per_ue: Dict[str, Dict[str, float]] = {}
        for sample in samples:
            stats = per_ue.setdefault(sample["ue_id"], {"samples": 0, "gain_sum": 0.0, "ack_sum": 0.0})
            stats["samples"] += 1
            stats["gain_sum"] += sample["throughput_ml"] - sample["throughput_baseline"]
            stats["ack_sum"] += sample["harq_ack"]

        for ue_id, stats in per_ue.items():
            total = stats["samples"]
            stats["avg_gain"] = round(stats["gain_sum"] / total, 4) if total else 0.0
            stats["ack_rate"] = round(stats["ack_sum"] / total, 4) if total else 0.0
            stats.pop("gain_sum", None)
            stats.pop("ack_sum", None)

        return {
            "recommended_offset": recommended_offset,
            "avg_gain": round(avg_gain, 4),
            "avg_delta_mcs": round(avg_delta, 4),
            "ack_rate": round(ack_rate, 4),
            "per_ue": per_ue,
            "inference_samples": len(inference),
        }

    def _recommend_offset(self, avg_delta: float, avg_gain: float, ack_rate: float) -> int:
        target_ack = 1 - TARGET_BLER
        offset = self.params.ml_gain_offset
        if ack_rate < target_ack - 0.05:
            return max(0, offset - 1)
        if ack_rate > target_ack + 0.05:
            return min(10, offset + 1)
        if avg_delta > 0.2:
            return min(10, max(0, round(avg_delta)))
        if avg_gain > 0.5:
            return min(10, offset + 1)
        if avg_gain < -0.5:
            return max(0, offset - 1)
        return offset

    def training_status(self) -> Dict[str, Any]:
        return self.training_job.to_dict()

    async def _run_auto_training(self, rows: List[Dict[str, Any]]) -> None:
        async with self.lock:
            if self.training_job.status == "running":
                logger.info("Auto-training skipped because another job is running")
                return
        await self.train_from_snapshot(rows, source="cycle_auto")

    async def _simulate_training_delay(self, sample_count: int) -> None:
        batches = max(2, min(5, sample_count // 200 or 2))
        for _ in range(batches):
            await asyncio.sleep(random.uniform(0.2, 0.45))

    def params_dict(self) -> Dict[str, Any]:
        return {
            "training_window": self.params.training_window,
            "inference_window": self.params.inference_window,
            "cycle_length": self.params.cycle_length,
            "tick_interval": self.params.tick_interval,
            "olla_step_up": self.params.olla_step_up,
            "olla_step_down": self.params.olla_step_down,
            "ml_gain_offset": self.params.ml_gain_offset,
            "snapshot_depth": self.params.snapshot_depth,
            "auto_training": self.params.auto_training,
        }


# -----------------------------------------------------------------------------
# FastAPI application
# -----------------------------------------------------------------------------


app = FastAPI(title="5G gNodeB LA Simulator", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ws_manager = WebSocketManager()
engine = SimulationEngine(UE_IDS, ws_manager)


@app.on_event("startup")
async def startup_event() -> None:
    asyncio.create_task(engine.run())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


@app.post("/toggle_ml/{ue_id}")
async def toggle_ml(ue_id: str) -> Dict[str, Any]:
    if ue_id not in engine.ues:
        raise HTTPException(status_code=404, detail=f"Unknown UE {ue_id}")
    await engine.toggle_ml(ue_id)
    return {"ue_id": ue_id, "ml_enabled": engine.ues[ue_id].ml_enabled}


@app.post("/pause")
async def pause() -> Dict[str, Any]:
    await engine.pause()
    return {"status": "paused"}


@app.post("/resume")
async def resume() -> Dict[str, Any]:
    await engine.resume()
    return {"status": "running"}


@app.post("/reset")
async def reset() -> Dict[str, Any]:
    await engine.reset()
    return {"status": "reset", "tti": engine.tt_counter}


@app.post("/params")
async def update_params(payload: ParamUpdate) -> Dict[str, Any]:
    params = await engine.update_params(payload)
    return params


@app.get("/params")
async def get_params() -> Dict[str, Any]:
    return engine.params_dict()


@app.get("/snapshot")
async def snapshot(limit: Optional[int] = 2000) -> PlainTextResponse:
    rows = await engine.get_snapshot(limit)
    if not rows:
        return PlainTextResponse("TTI,UE_ID,CQI,SINR,OLLA,HARQ_ACK,ACK_Rate,MCS_Baseline,"
                                 "MCS_ML,Throughput_Baseline,Throughput_ML,Gain,TrainingActive,"
                                 "ML_Enabled,Timestamp\n", media_type="text/csv")

    headers = list(rows[0].keys())
    csv_lines = [",".join(headers)]
    for row in rows:
        csv_lines.append(",".join(str(row[h]) for h in headers))
    csv_text = "\n".join(csv_lines)
    return PlainTextResponse(content=csv_text, media_type="text/csv")


@app.post("/train")
async def train(file: UploadFile = File(...)) -> Dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")

    reader = csv.DictReader(StringIO(text))
    rows = [row for row in reader]
    if not rows:
        raise HTTPException(status_code=400, detail="CSV missing rows or headers")

    result = await engine.train_from_snapshot(rows)
    return result


@app.get("/train/status")
async def train_status() -> Dict[str, Any]:
    return engine.training_status()


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "message": "5G gNodeB Link Adaptation simulator running",
        "ws": "/ws",
        "controls": [
            "/toggle_ml/{ue_id}",
            "/pause",
            "/resume",
            "/reset",
            "/params",
            "/snapshot",
            "/train",
            "/train/status",
        ],
    }
