"""
MindPrint X — Behavioral Profile (Sprint 1 fix)
================================================
Hybrid scorer: SVM + robust z-score + cosine similarity.

Key fix: only scores on ACTIVE dimensions (not stuck at 0.5).
Dead dimensions (keyboard_raw/scroll not yet wired to enroll form)
were poisoning the score. Now masked out automatically.
"""
import numpy as np
import pickle
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

try:
    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    logger.warning("scikit-learn not found — using statistical scorer")


def _now():
    return datetime.now(timezone.utc).isoformat()


# ── Bounded FIFO constant ─────────────────────────────────────────────────────
# Caps the number of biometric vectors stored in a profile's history.
# Prevents unbounded SVM training time and database bloat while keeping
# enough recent data for a stable decision boundary.
MAX_PROFILE_VECTORS = 1000


class MindPrint:
    MIN_SAMPLES_FOR_SVM = 6
    UPDATE_THRESHOLD    = 0.80   # aligned with ABSORPTION_THRESHOLD (anti-poisoning)

    def __init__(self, user_id: str):
        self.user_id      = user_id
        self.created_at   = _now()
        self.last_updated = _now()
        self.sample_count = 0
        self.is_trained   = False
        self.feature_dim  = 32

        self._history: List[np.ndarray] = []
        self._mean:    Optional[np.ndarray] = None
        self._std:     Optional[np.ndarray] = None
        self._median:  Optional[np.ndarray] = None
        self._iqr:     Optional[np.ndarray] = None
        self._active_mask: Optional[np.ndarray] = None  # dims with real variance

        if SKLEARN_OK:
            self.scaler = StandardScaler()
            self.model  = OneClassSVM(kernel='rbf', gamma='scale', nu=0.3)
        else:
            self.scaler = None
            self.model  = None

    # ── Active dimension detection ────────────────────────────────────────────
    def _compute_active_mask(self, X: np.ndarray) -> np.ndarray:
        """
        Find dimensions that carry real signal — not stuck at 0.5.
        A dimension is 'active' if its std > 0.02 OR its mean differs from 0.5 by > 0.05.
        """
        std_active  = np.std(X, axis=0) > 0.02
        mean_active = np.abs(np.mean(X, axis=0) - 0.5) > 0.05
        mask = std_active | mean_active
        n_active = int(np.sum(mask))
        logger.info(f"[{self.user_id}] Active features: {n_active}/{X.shape[1]}")
        # Always keep at least 5 dims even if all look flat
        if n_active < 5:
            # Fall back to keeping dims with highest variance
            variances = np.var(X, axis=0)
            top5 = np.argsort(variances)[-5:]
            mask[top5] = True
        return mask

    # ── Training ──────────────────────────────────────────────────────────────
    def enroll(self, vectors: List[np.ndarray]) -> None:
        # ── Bounded FIFO: keep only the most recent vectors ──────────
        if len(vectors) > MAX_PROFILE_VECTORS:
            vectors = vectors[-MAX_PROFILE_VECTORS:]
        X = np.array(vectors, dtype=np.float64)
        self.feature_dim  = X.shape[1]
        self._history     = list(vectors)
        self.sample_count = len(vectors)

        # Detect which dimensions have real signal
        self._active_mask = self._compute_active_mask(X)
        X_active = X[:, self._active_mask]

        # Statistical baseline (always computed — used in hybrid scoring)
        self._mean   = np.mean(X_active, axis=0)
        self._std    = np.std(X_active, axis=0) + 1e-8
        self._median = np.median(X_active, axis=0)
        q75, q25     = np.percentile(X_active, [75, 25], axis=0)
        self._iqr    = (q75 - q25) + 1e-8

        # SVM on active dims only
        if SKLEARN_OK and self.sample_count >= self.MIN_SAMPLES_FOR_SVM:
            try:
                self.scaler.fit(X_active)
                self.model.fit(self.scaler.transform(X_active))
                logger.info(f"[{self.user_id}] SVM trained on "
                            f"{int(np.sum(self._active_mask))} active dims, "
                            f"{self.sample_count} samples")
            except Exception as e:
                logger.warning(f"SVM fit failed: {e} — statistical only")
        else:
            logger.info(f"[{self.user_id}] Cold-start statistical scorer "
                        f"({self.sample_count} samples, need {self.MIN_SAMPLES_FOR_SVM} for SVM)")

        self.is_trained   = True
        self.last_updated = _now()

    def update(self, vector: np.ndarray, confidence: float) -> None:
        vector = self._align_dim(vector)

        # ── 1. The Startup "God-Mode" Burn-In Phase ──
        # Force the model to unconditionally learn your first 50 samples
        if self.sample_count < 50:
            self._history.append(vector)
            self.sample_count += 1
            
            logger.info(f"[{self.user_id}] Absorbing raw biometric data... ({self.sample_count}/50)")
            
            # Continuously retrain the SVM on every tick once we hit 6 samples
            if self.sample_count >= self.MIN_SAMPLES_FOR_SVM:
                try:
                    self.enroll(self._history)
                except Exception as e:
                    logger.debug(f"Retrain skip: {e}")
            return # Skip the security filter completely during burn-in

        # ── 2. Standard Production Security Filter ──
        # Only reached AFTER you have 50 perfect baseline samples
        if confidence < self.UPDATE_THRESHOLD:
            return

        self._history.append(vector)
        if len(self._history) > MAX_PROFILE_VECTORS:
            self._history = self._history[-MAX_PROFILE_VECTORS:]
        self.sample_count += 1
        self.last_updated  = _now()
        
        try:
            self.enroll(self._history)
        except Exception as e:
            logger.debug(f"Online update failed: {e}")

    # ── Scoring ───────────────────────────────────────────────────────────────
    def score(self, vector: np.ndarray) -> float:
        if not self.is_trained or self._active_mask is None:
            return 0.5

        vector = self._align_dim(vector)
        v_active = vector[self._active_mask]

        scores = []

        # 1. SVM (45% weight) — only when enough samples
        if (SKLEARN_OK and self.model is not None
                and self.sample_count >= self.MIN_SAMPLES_FOR_SVM):
            try:
                s = self._svm_score(v_active)
                scores.append(("svm", s, 0.45))
            except Exception as e:
                logger.debug(f"SVM score error: {e}")

        # 2. Robust z-score (40% weight) — works well even cold-start
        if self._median is not None:
            s = self._robust_score(v_active)
            scores.append(("robust", s, 0.40))

        # 3. Cosine similarity (15% weight)
        if self._mean is not None:
            s = self._cosine_score(v_active)
            scores.append(("cosine", s, 0.15))

        if not scores:
            return 0.5

        total_w = sum(w for _, _, w in scores)
        final   = sum(s * w for _, s, w in scores) / total_w

        logger.info(
            f"[{self.user_id}] " +
            " | ".join(f"{n}={s:.3f}" for n, s, w in scores) +
            f" → FINAL={final:.3f}"
        )
        return float(np.clip(final, 0.0, 1.0))

    def _svm_score(self, v: np.ndarray) -> float:
        X = self.scaler.transform(v.reshape(1, -1))
        raw = float(self.model.decision_function(X)[0])
        return float(1.0 / (1.0 + np.exp(-raw * 1.5)))

    def _robust_score(self, v: np.ndarray) -> float:
        z = np.abs((v - self._median) / self._iqr)
        z = np.clip(z, 0, 3)
        # Ignore the top 20% worst features (most variable ones)
        # so one weird feature can't tank the whole score
        n_ignore = max(1, int(len(z) * 0.2))
        z_trimmed = np.sort(z)[:-n_ignore]
        mean_z = float(np.mean(z_trimmed))
        return float(max(0.0, 1.0 - mean_z / 2.5))

    def _cosine_score(self, v: np.ndarray) -> float:
        nv = np.linalg.norm(v)
        nm = np.linalg.norm(self._mean)
        if nv < 1e-8 or nm < 1e-8:
            return 0.5
        cos = float(np.dot(v, self._mean) / (nv * nm))
        return float((cos + 1.0) / 2.0)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _align_dim(self, vector: np.ndarray) -> np.ndarray:
        if vector.shape[0] == self.feature_dim:
            return vector
        if vector.shape[0] < self.feature_dim:
            padded = np.full(self.feature_dim, 0.5)
            padded[:vector.shape[0]] = vector
            return padded
        return vector[:self.feature_dim]

    # ── Serialization ─────────────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "user_id":      self.user_id,
            "created_at":   self.created_at,
            "last_updated": self.last_updated,
            "sample_count": self.sample_count,
            "is_trained":   self.is_trained,
            "feature_dim":  self.feature_dim,
            "history":      [v.tolist() for v in self._history],
        }
        if self._active_mask is not None:
            d["active_mask"] = self._active_mask.tolist()
        if self._mean is not None:
            d["mean"]   = self._mean.tolist()
            d["std"]    = self._std.tolist()
            d["median"] = self._median.tolist()
            d["iqr"]    = self._iqr.tolist()
        if SKLEARN_OK and self.is_trained and self.sample_count >= self.MIN_SAMPLES_FOR_SVM:
            try:
                d["model_hex"]    = pickle.dumps(self.model).hex()
                if hasattr(self.scaler, 'mean_'):
                    d["scaler_mean"]  = self.scaler.mean_.tolist()
                    d["scaler_scale"] = self.scaler.scale_.tolist()
            except Exception as e:
                logger.warning(f"Model serialize failed: {e}")
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "MindPrint":
        mp = cls(d["user_id"])
        mp.created_at   = d.get("created_at", _now())
        mp.last_updated = d.get("last_updated", _now())
        mp.sample_count = d.get("sample_count", 0)
        mp.is_trained   = d.get("is_trained", False)
        mp.feature_dim  = d.get("feature_dim", 32)
        mp._history     = [np.array(v) for v in d.get("history", [])]

        if d.get("active_mask") is not None:
            mp._active_mask = np.array(d["active_mask"], dtype=bool)
        if d.get("mean"):
            mp._mean   = np.array(d["mean"])
            mp._std    = np.array(d["std"])
            mp._median = np.array(d["median"])
            mp._iqr    = np.array(d["iqr"])
        if SKLEARN_OK and d.get("model_hex"):
            try:
                mp.model = pickle.loads(bytes.fromhex(d["model_hex"]))
                if d.get("scaler_mean"):
                    mp.scaler.mean_           = np.array(d["scaler_mean"])
                    mp.scaler.scale_          = np.array(d["scaler_scale"])
                    mp.scaler.var_            = mp.scaler.scale_ ** 2
                    mp.scaler.n_features_in_  = len(d["scaler_mean"])
                    mp.scaler.n_samples_seen_ = d["sample_count"]
            except Exception as e:
                logger.warning(f"Model deserialize: {e}")
        return mp