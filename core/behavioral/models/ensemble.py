"""
MindPrint X — Dynamic Weighting Ensemble Scorer
=================================================
Sits between the daemon and ContinuousAuthMonitor.

Provides:
  - Independent per-pipeline scoring (typing, voice, cursor, blink, face)
  - Dynamic Sensor Masking: removes inactive sensors from calculation
  - Mathematical scale-up of remaining active sensors to maintain stable score
  - Face-lost instant score-zero
  - EMA smoothing (alpha=0.15) on final output
"""

import time
import logging
import numpy as np
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)

# ── Feature dimension mapping per biometric pipeline ──────────────────────────
# These correspond to the CLEAN, non-overlapping dims in fusion.py's 32-dim vector.
PIPELINE_DIMS = {
    "typing": [0, 1, 2, 3],            # wpm, accuracy, error_rate, chars/sec
    "cursor": [4, 5, 6, 7, 14, 15],    # avg/max speed, movement density, hover, dir_changes, tremor
    "blink":  [8, 9],                   # blink_rate, blink_duration
    "voice":  [10, 11, 12],             # pitch, energy, tempo
}

# 1. Define a "Confidence Weight" for each sensor.
CONFIDENCE_WEIGHTS = {
    "typing": 0.4,
    "voice":  0.3,
    "cursor": 0.2,
    "blink":  0.1,
    "face":   0.2, # Face acts as a powerful anchor when active
}


class EnsembleScorer:
    """
    Dynamic Weighting Ensemble with Dynamic Sensor Masking.

    - Called every 1 second from the daemon's ensemble loop.
    - Uses cached per-pipeline scores computed by the 30s analysis loop.
    - Applies dynamic sensor masking based on sensor activity.
    """

    EMA_ALPHA = 0.15       # smoothing factor

    def __init__(self):
        # Per-pipeline cached scores (updated by the 30s analysis loop)
        self._pipeline_scores: Dict[str, Optional[float]] = {
            "typing": None, "cursor": None, "blink": None, "voice": None,
        }

        # State tracking
        self._last_good_score: float = 0.5
        self._ema_score: float = 0.5
        self._face_detected: bool = False

        self._consecutive_low_cosine: Dict[str, int] = {}
        self._force_lock: bool = False

        # Per-pipeline statistical baselines from enrolled profile
        self._pipeline_stats: Dict[str, Dict] = {}
        self._stats_computed: bool = False

    # ── Profile Statistics ────────────────────────────────────────────────────

    def compute_pipeline_stats(self, mindprint) -> None:
        """
        Pre-compute per-pipeline statistical baselines from the enrolled
        profile's history vectors. Called once at startup and after retrains.
        """
        history = getattr(mindprint, '_history', [])
        if len(history) < 2:
            logger.warning("[Ensemble] Insufficient history for pipeline stats")
            return

        X = np.array(history, dtype=np.float64)

        for name, dims in PIPELINE_DIMS.items():
            valid_dims = [d for d in dims if d < X.shape[1]]
            if not valid_dims:
                continue
            pipeline_data = X[:, valid_dims]
            self._pipeline_stats[name] = {
                "median": np.median(pipeline_data, axis=0),
                "iqr":    (np.percentile(pipeline_data, 75, axis=0)
                           - np.percentile(pipeline_data, 25, axis=0)) + 1e-8,
                "mean":   np.mean(pipeline_data, axis=0),
                "dims":   valid_dims,
            }

        self._stats_computed = True
        logger.info(f"[Ensemble] Pipeline stats computed: {list(self._pipeline_stats.keys())}")

    # ── Per-Pipeline Scoring ──────────────────────────────────────────────────

    def score_pipeline(self, feature_vector: np.ndarray, pipeline: str) -> Optional[float]:
        """
        Score a single pipeline against its enrolled baseline using
        robust z-score (same algorithm as MindPrint._robust_score).
        """
        if pipeline not in self._pipeline_stats:
            return None

        stats = self._pipeline_stats[pipeline]
        v = feature_vector[stats["dims"]]

        # ── High-Sensitivity Mode: Cosine Similarity Drop Detection ──
        mean_vec = stats["mean"]
        norm_v = np.linalg.norm(v)
        norm_mean = np.linalg.norm(mean_vec)
        if norm_v > 0 and norm_mean > 0:
            cos_sim = float(np.dot(v, mean_vec) / (norm_v * norm_mean))
        else:
            cos_sim = 0.0

        if cos_sim < 0.85:
            self._consecutive_low_cosine[pipeline] = self._consecutive_low_cosine.get(pipeline, 0) + 1
            if self._consecutive_low_cosine[pipeline] >= 3:
                if pipeline == "voice":
                    logger.warning(f"[Ensemble] ⚠ HIGH-SENSITIVITY SPIKE: {pipeline} Cosine Sim = {cos_sim:.2f} (Optional pipeline, suppressing lock)")
                else:
                    logger.warning(f"[Ensemble] ⚠ HIGH-SENSITIVITY SPIKE: {pipeline} Cosine Sim = {cos_sim:.2f} for 3 cycles! Flagging lock.")
                    self._force_lock = True
        else:
            self._consecutive_low_cosine[pipeline] = 0

        # ── Robust Z-Score ──
        z = np.abs((v - stats["median"]) / stats["iqr"])
        z = np.clip(z, 0, 3)

        if len(z) > 2:
            n_ignore = max(1, int(len(z) * 0.2))
            z_trimmed = np.sort(z)[:-n_ignore]
        else:
            z_trimmed = z

        mean_z = float(np.mean(z_trimmed))
        return float(max(0.0, 1.0 - mean_z / 2.5))

    def update_pipeline_scores(
        self,
        feature_vector: np.ndarray,
        active_pipelines: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Optional[float]]:
        """
        Called by the 30-second analysis loop after computing a new feature vector.

        Dynamic Sensor Masking
        ----------------------
        2. If a sensor has zero activity for the last 30 seconds, it must be 
        removed from the calculation entirely (set to None), NOT treated as a zero.
        """
        if not self._stats_computed:
            return self._pipeline_scores

        for name, dims in PIPELINE_DIMS.items():
            is_zero_activity = False

            if active_pipelines is not None:
                # Explicit mask supplied
                if not active_pipelines.get(name, False):
                    is_zero_activity = True
            else:
                # Fallback: infer activity from feature values
                valid_dims = [d for d in dims if d < len(feature_vector)]
                if valid_dims and np.all(np.abs(feature_vector[valid_dims]) < 1e-9):
                    is_zero_activity = True

            if is_zero_activity:
                # Rule 2: Remove from calculation entirely
                self._pipeline_scores[name] = None
                continue

            score = self.score_pipeline(feature_vector, name)
            if score is not None:
                self._pipeline_scores[name] = score

        logger.info(
            "[Ensemble] Pipeline scores (masked): " +
            " | ".join(
                f"{k}={v:.3f}" if v is not None else f"{k}=null"
                for k, v in self._pipeline_scores.items()
            )
        )
        return self._pipeline_scores

    # ── 1-Second Scoring Cycle ────────────────────────────────────────────────

    def score_cycle(
        self,
        typing_active: bool,
        cursor_active: bool,
        voice_active: bool,
        blink_active: bool,
        face_detected: bool,
    ) -> Dict[str, Any]:
        """
        Called every 1 second. Computes the dynamic weighted ensemble score.
        Returns a dict with all scoring metadata for the status API.
        """
        self._face_detected = face_detected

        activity = {
            "typing": typing_active,
            "cursor": cursor_active,
            "voice":  voice_active,
            "blink":  blink_active,
        }

        # ── Compute Dynamic Score ─────────────────────────────────────────────
        result = self._score_active(activity, face_detected)

        # ── EMA smoothing ─────────────────────────────────────────────────────
        raw = result["raw_score"]
        if not face_detected:
            # Face lost -> immediate hard-reset to 0.0 (no smoothing delay)
            self._ema_score = 0.0
        else:
            self._ema_score = self.EMA_ALPHA * raw + (1.0 - self.EMA_ALPHA) * self._ema_score

        result["final_score"] = round(self._ema_score, 4)
        result["face_detected"] = face_detected
        result["idle_duration_sec"] = 0.0 # Legacy key for dashboard
        
        result["force_lock"] = self._force_lock
        if self._force_lock:
            self._force_lock = False  # Reset after reporting
            
        result["pipeline_scores"] = {
            k: round(v, 4) if v is not None else None
            for k, v in self._pipeline_scores.items()
        }

        return result

    # ── Dynamic Masking Score Logic ───────────────────────────────────────────

    def _score_active(self, activity: Dict[str, bool], face_detected: bool) -> Dict[str, Any]:
        """
        3. If a sensor is removed (None or inactive), the weights of the remaining 
        active sensors must be mathematically scaled up so FINAL score remains stable.
        4. The system MUST NOT drop the score just because the user stopped typing,
        provided the Face/Blink sensor still detects the user.
        """
        # ── FACE LOST: Instant zero ──────────────────────────────────────────
        if not face_detected:
            logger.warning("[Ensemble] ⚠ FACE LOST — score → 0.0")
            return {
                "raw_score": 0.0,
                "mode": "masked",
                "active_weights": {"typing": 0.0, "cursor": 0.0, "voice": 0.0, "blink": 0.0, "face": 0.0},
                "trust_remaining": 0.0,
            }

        active_weights = {}
        active_scores = {}

        for pipeline, is_active in activity.items():
            cached = self._pipeline_scores.get(pipeline)
            # Rule 2: If removed from calculation entirely (cached is None), it's excluded
            if is_active and cached is not None:
                active_weights[pipeline] = CONFIDENCE_WEIGHTS[pipeline]
                active_scores[pipeline] = cached
            else:
                active_weights[pipeline] = 0.0

        # Face is active, give it confidence weight and 1.0 score (since detected)
        active_weights["face"] = CONFIDENCE_WEIGHTS["face"]
        active_scores["face"] = 1.0

        # Rule 3: mathematically scaled up
        total_w = sum(active_weights.values())

        if total_w < 1e-8:
            raw = self._last_good_score
        else:
            raw = sum(
                active_scores[p] * active_weights[p] for p in active_scores
            ) / total_w
            self._last_good_score = raw

        # Normalize weights for reporting
        normalized = {
            p: round(w / total_w, 4) if total_w > 1e-8 else 0.0
            for p, w in active_weights.items()
        }

        return {
            "raw_score": raw,
            "mode": "masked",
            "active_weights": normalized,
            "trust_remaining": 1.0,
        }

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_idle(self) -> bool:
        # Legacy property to maintain API compatibility
        return False

    @property
    def ema_score(self) -> float:
        return self._ema_score
