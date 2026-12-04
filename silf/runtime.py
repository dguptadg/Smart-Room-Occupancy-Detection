"""Portable checkpoint loading and batch inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import SENSENet
from .preprocessing import FRAME, HISTORY, WARMUP, aggregate, features, model_inputs


ROOT = Path(__file__).resolve().parent.parent
DEFAULT = "forward_4"
OUTPUT_COLUMNS = ["session", "frame_start", "available_at", "sample_count",
                  "contiguous_frames", "status", "occupied_probability",
                  "occupied", "model"]


class Predictor:
    def __init__(self, name=DEFAULT, root=ROOT):
        manifest = json.loads((root / "models" / "manifest.json").read_text(encoding="utf-8"))
        self.name, self.threshold = name, manifest["threshold"]
        self.channels, self.snapshot = manifest["sequence_channels"], manifest["snapshot_features"]
        self.members = []
        for member in manifest["models"][name]["members"]:
            path = root / "models" / member["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
            with np.load(path, allow_pickle=False) as weights:
                model = SENSENet(self.channels, self.snapshot, hidden=32, blocks=3,
                                 k=3, dropout=.1, p_regime=.3, backbone="tcn")
                model.load_state_dict({k: torch.from_numpy(weights[k]) for k in model.state_dict()})
                norm = {k: weights[k] for k in ("mu_a", "sd_a", "mu_b", "sd_b")}
            self.members.append((model.eval(), norm))

    @torch.inference_mode()
    def probabilities(self, temporal, snapshot, batch=2048):
        results = []
        for offset in range(0, len(temporal), batch):
            a, b = temporal[offset:offset + batch], snapshot[offset:offset + batch]
            members = []
            for model, norm in self.members:
                scaled_a = ((a - norm["mu_a"]) / norm["sd_a"]).astype(np.float32)
                scaled_b = ((b - norm["mu_b"]) / norm["sd_b"]).astype(np.float32)
                logits = model(torch.from_numpy(scaled_a), torch.from_numpy(scaled_b))
                members.append(torch.sigmoid(logits).numpy())
            results.append(np.mean(np.asarray(members, dtype=np.float64), axis=0))
        return np.concatenate(results) if results else np.empty(0, dtype=np.float64)

    def scores(self, segment, endpoints):
        table = features(segment)
        a, b = model_inputs(table, endpoints, self.channels, self.snapshot)
        valid = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=1)
        result = np.full(len(endpoints), np.nan)
        result[valid] = self.probabilities(a[valid], b[valid])
        return result


def output_row(session, timestamp, samples, history, status, model, probability=None):
    return {"session": session, "frame_start": timestamp, "available_at": timestamp + FRAME,
            "sample_count": samples, "contiguous_frames": history, "status": status,
            "occupied_probability": probability,
            "occupied": None if probability is None else int(probability >= model.threshold),
            "model": model.name}


def predict_recordings(raw, model, *, through=None, use_archive_warmup=False):
    """Use supplied sample times. Keep the open last bin unless closure is known."""
    output = []
    for session, group in raw.groupby("session", sort=False):
        start = group.timestamp.min()
        retained = group.loc[~group.sensor_warmup] if use_archive_warmup else group.loc[group.timestamp >= start + WARMUP]
        cutoff = group.timestamp.max() if through is None else through
        frames = aggregate(retained)
        frames = frames.loc[frames.frame_start + FRAME <= cutoff].reset_index(drop=True)
        good = frames.loc[frames.n_samples >= 3]
        segments = good.frame_start.diff().ne(FRAME).cumsum()
        rows = {}
        for _, segment in good.groupby(segments, sort=False):
            endpoints = np.arange(HISTORY - 1, len(segment))
            scores = model.scores(segment, endpoints) if len(endpoints) else []
            for position, frame in enumerate(segment.itertuples()):
                probability = None
                status = "building_history"
                if position >= HISTORY - 1:
                    score = scores[position - HISTORY + 1]
                    status = "ready" if np.isfinite(score) else "invalid_features"
                    if status == "ready":
                        probability = float(score)
                rows[frame.frame_start] = output_row(session, frame.frame_start, frame.n_samples,
                                                    position + 1, status, model, probability)
        for frame in frames.itertuples():
            output.append(rows.get(frame.frame_start) or
                          output_row(session, frame.frame_start, frame.n_samples, 0,
                                     "insufficient_samples", model))
    return pd.DataFrame(output, columns=OUTPUT_COLUMNS)
