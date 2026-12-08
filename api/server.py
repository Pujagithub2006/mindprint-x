"""
MindPrint X — Flask API Server
================================
Thin API layer. All business logic lives in core/.
This file only handles HTTP routing and request/response marshaling.
"""

import os
import sys

# Ensure mindprint_x root is on sys.path (needed when running api/server.py directly)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json
import secrets
import subprocess
import logging
import numpy as np
from datetime import datetime
from typing import Dict, Any

from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS

# Core imports
from core.security.vault import ProfileVault
from core.behavioral.models.profile import MindPrint
from core.behavioral.models.continuous import ContinuousAuthMonitor, AuthState
from core.behavioral.features.fusion import extract_features
from storage.db import Database

# ── App Setup ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="../templates")
app.secret_key = os.environ.get("MINDPRINT_SECRET", secrets.token_hex(32))
CORS(app)

# ── Services ──────────────────────────────────────────────────────────────────

db = Database(os.environ.get("MINDPRINT_DB", "mindprint.db"))
vault = ProfileVault()

# In-memory session monitors (user_id → ContinuousAuthMonitor)
_active_monitors: Dict[str, ContinuousAuthMonitor] = {}

AUTH_THRESHOLD = 0.60  # Sprint 1: higher sensitivity threshold

# ── Global error handlers — always return JSON, never HTML ───────────────────
@app.errorhandler(Exception)
def handle_exception(e):
    logger.exception(f"Unhandled: {e}")
    return jsonify({"success": False, "message": str(e)}), 500

@app.errorhandler(404)
def handle_404(e):
    return jsonify({"success": False, "message": "Not found"}), 404

@app.errorhandler(405)
def handle_405(e):
    return jsonify({"success": False, "message": "Method not allowed"}), 405

# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default

def _get_or_load_mindprint(user_id: str) -> MindPrint:
    """Load decrypted MindPrint profile for a user."""
    user = db.get_user(user_id)
    if not user:
        raise ValueError(f"User not found: {user_id}")

    profile_row = db.get_latest_profile(user_id)
    if not profile_row:
        raise ValueError(f"No profile found for: {user_id}")

    profile_data = vault.unseal(
        sealed=profile_row["sealed_blob"],
        kyber_secret_key=user["kyber_secret_key"],
        dilithium_public_key=user["dilithium_public_key"],
    )
    return MindPrint.from_dict(profile_data)

def _build_feature_vector_from_session(session_id: str) -> np.ndarray:
    """Aggregate session data into a feature vector."""
    typing_rows = db.get_session_data(session_id, "typing")
    cursor_rows = db.get_session_data(session_id, "cursor")
    blink_rows = db.get_session_data(session_id, "blink")
    voice_rows = db.get_session_data(session_id, "voice")

    # Average typing across multiple samples
    typing = None
    if typing_rows:
        wpms = [r["data"]["wpm"] for r in typing_rows]
        accs = [r["data"]["accuracy"] for r in typing_rows]
        typing = {
            "wpm": float(np.mean(wpms)),
            "accuracy": float(np.mean(accs)),
            "errors": typing_rows[-1]["data"].get("errors", 0),
            "keystrokes": typing_rows[-1]["data"].get("keystrokes", 1),
            "time_taken": typing_rows[-1]["data"].get("time_taken", 1),
        }

    cursor = cursor_rows[-1]["data"] if cursor_rows else None
    blink = blink_rows[-1]["data"] if blink_rows else None

    voice = None
    if voice_rows:
        pitches = [r["data"]["pitch_avg"] for r in voice_rows]
        energies = [r["data"]["energy_avg"] for r in voice_rows]
        tempos = [r["data"]["tempo"] for r in voice_rows]
        voice = {
            "pitch_avg": float(np.mean(pitches)),
            "energy_avg": float(np.mean(energies)),
            "tempo": float(np.mean(tempos)),
        }

    # Extract keyboard_raw from last typing sample for feature dims 18-21
    keyboard_raw = None
    if typing_rows:
        keyboard_raw = typing_rows[-1]["data"].get("keyboard_raw")

    return extract_features(typing=typing, cursor=cursor, blink=blink,
                            voice=voice, keyboard_raw=keyboard_raw)


# ── (Data Collection APIs removed — daemon handles all sensor collection) ────


# ── Enrollment ────────────────────────────────────────────────────────────────

@app.route("/api/check_user", methods=["POST"])
def check_user():
    user_id = request.json.get("user_id", "").strip()
    return jsonify({"exists": db.user_exists(user_id)})

@app.route("/api/enroll", methods=["POST"])
def enroll_user():
    """
    Daemon-Native Provisioning enrollment.
    Step 1 (handled by UI): User enters username + agrees to consent warning.
    Step 2 (this route):    Generate PQC keys, create DB entry, launch daemon.
    NO feature vectors are collected here — the daemon handles all training.
    """
    try:
        data = request.json
        user_id = data.get("user_id", "").strip()

        if not user_id:
            return jsonify({"success": False, "message": "User ID required"}), 400

        if db.user_exists(user_id):
            return jsonify({"success": False, "message": "User already exists"}), 400

        # ── Generate PQC cryptographic keys (ML-KEM-1024 + ML-DSA-65) ─────
        keys = vault.generate_user_keys()

        # ── Create database entry (keys only — NO profile yet) ────────────
        db.create_user(
            user_id=user_id,
            kyber_public=keys["kyber_public"],
            kyber_secret=keys["kyber_secret"],
            dilithium_public=keys["dilithium_public"],
            dilithium_secret=keys["dilithium_secret"],
        )

        pqc_status = "Quantum-Safe (Kyber1024+Dilithium3)" if vault.is_quantum_safe() \
                     else "Classical (X25519+Ed25519) — install liboqs for PQC"

        # ── Launch daemon in PROVISIONING_MODE (background, no-lock) ──────
        daemon_cmd = [
            sys.executable,
            os.path.join(ROOT, "daemon", "service.py"),
            "--user", user_id,
            "--no-lock",
        ]
        try:
            subprocess.Popen(
                daemon_cmd,
                cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info(f"Daemon launched for provisioning: {' '.join(daemon_cmd)}")
        except Exception as spawn_err:
            logger.error(f"Daemon launch failed: {spawn_err}")
            # Enrollment still succeeded (user + keys exist) — daemon can
            # be started manually later.

        logger.info(f"Enrolled user: {user_id} | {pqc_status} | Daemon provisioning started")

        return jsonify({
            "success": True,
            "message": "Training initiated. You may close this window.",
            "user_id": user_id,
            "security": pqc_status,
        })

    except Exception as e:
        logger.exception(f"Enrollment error: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

# ── (Finalize endpoint removed — daemon handles profile training) ─────────────


# ── Authentication ────────────────────────────────────────────────────────────

@app.route("/api/authenticate", methods=["POST"])
def authenticate_user():
    try:
        data = request.json
        user_id = data.get("user_id", "").strip()
        session_id = data.get("session_id", "")

        if not db.user_exists(user_id):
            return jsonify({"success": False, "message": "User not found",
                            "overall_score": 0, "biometric_scores": {}}), 404

        # Load and decrypt profile
        mindprint = _get_or_load_mindprint(user_id)

        # Build feature vector from this login session
        feature_vector = _build_feature_vector_from_session(session_id)

        # Score against profile
        confidence = mindprint.score(feature_vector)
        success = confidence >= AUTH_THRESHOLD

        # Get per-modality breakdown from feature vector
        fv = feature_vector.tolist()
        DEFAULT = 0.5
        def _mscore(dims):
            vals = [fv[i] for i in dims if i < len(fv) and abs(fv[i] - DEFAULT) > 1e-6]
            return round(sum(vals) / len(vals) * 100, 1) if vals else None

        biometric_scores = {
            "typing": _mscore([0, 1, 2, 3, 18, 19, 20, 21]),
            "cursor": _mscore([4, 5, 6, 7, 14, 15]),
            "blink":  _mscore([8, 9]),
            "voice":  _mscore([10, 11, 12]),
        }
        biometric_scores = {k: v for k, v in biometric_scores.items() if v is not None}

        # Log event
        db.log_auth_event(
            user_id=user_id,
            session_id=session_id,
            state="authenticated" if success else "failed",
            confidence=confidence,
            success=success,
            biometric_scores=biometric_scores,
            feature_vector=feature_vector.tolist(),
        )

        # Update monitor if active
        if user_id in _active_monitors:
            _active_monitors[user_id].update(feature_vector)

        # If successful, update profile with new data
        if success:
            mindprint.update(feature_vector, confidence)

        return jsonify({
            "success": bool(success),
            "overall_score": round(confidence * 100, 1),
            "biometric_scores": biometric_scores,
            "threshold": round(AUTH_THRESHOLD * 100, 1),
            "message": "Authentication successful" if success
                       else f"Score {confidence*100:.1f}% below threshold {AUTH_THRESHOLD*100:.1f}%",
        })

    except Exception as e:
        logger.exception(f"Auth error: {e}")
        return jsonify({"success": False, "message": str(e),
                        "overall_score": 0, "biometric_scores": {}}), 500


# ── Continuous Auth API ────────────────────────────────────────────────────────

@app.route("/api/continuous/status", methods=["GET"])
def continuous_status():
    user_id = request.args.get("user_id", "")
    if user_id in _active_monitors:
        return jsonify(_active_monitors[user_id].summary)
    return jsonify({"state": "inactive", "user_id": user_id})

@app.route("/api/continuous/update", methods=["POST"])
def continuous_update():
    """Receive a behavioral observation during an active session."""
    try:
        data = request.json
        user_id = data.get("user_id", "")

        if user_id not in _active_monitors:
            mindprint = _get_or_load_mindprint(user_id)
            _active_monitors[user_id] = ContinuousAuthMonitor(user_id, mindprint)

        monitor = _active_monitors[user_id]

        fv = extract_features(
            typing=data.get("typing"),
            cursor=data.get("cursor"),
            blink=data.get("blink"),
            voice=data.get("voice"),
        )
        new_state = monitor.update(fv)

        return jsonify(monitor.summary)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Profile & Stats APIs ──────────────────────────────────────────────────────

@app.route("/api/profile/<user_id>", methods=["GET"])
def get_profile(user_id):
    if not db.user_exists(user_id):
        return jsonify({"error": "User not found"}), 404

    user = db.get_user(user_id)
    history = db.get_user_auth_history(user_id, limit=10)

    return jsonify({
        "user_id": user_id,
        "created_at": user["created_at"],
        "auth_history": history,
        "security": "quantum-safe" if vault.is_quantum_safe() else "classical",
    })

@app.route("/api/stats", methods=["GET"])
def get_stats():
    stats = db.get_auth_stats()
    stats["pqc_enabled"] = vault.is_quantum_safe()
    stats["encryption"] = "Kyber1024+AES256GCM+Dilithium3" if vault.is_quantum_safe() \
                          else "X25519+AES256GCM+Ed25519"
    return jsonify(stats)


# ── Web Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("auth_dashboard.html")

@app.route("/enroll")
def enroll_page():
    return render_template("enroll.html")

@app.route("/login")
def login_page():
    return render_template("login.html")

@app.route("/cursor_test")
def cursor_test():
    return render_template("cursor_test_page.html")

@app.route("/user_profile/<user_id>")
def user_profile_page(user_id):
    return render_template("user_profile.html", user_id=user_id)


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print(" MindPrint X — Production Authentication Server")
    print("=" * 65)
    print(f" PQC Status: {'✓ Kyber1024 + Dilithium3 (QUANTUM SAFE)' if vault.is_quantum_safe() else '⚠ Classical fallback (install liboqs for PQC)'}")
    print(f" Database:   {os.path.abspath('mindprint.db')}")
    print(" Endpoints:  http://127.0.0.1:5000/")
    print("=" * 65 + "\n")

    app.run(debug=False, host="127.0.0.1", port=5000)

# ── Dashboard API (Sprint 1) ──────────────────────────────────────────────────

@app.route("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")

@app.route("/api/dashboard/live", methods=["GET"])
def dashboard_live():
    """Live status — polled every 2s by dashboard."""
    user_id = request.args.get("user_id", "")

    # Try daemon status file first
    daemon_status = {}
    try:
        status_path = os.path.join(ROOT, "mindprint_daemon_status.json")
        if os.path.exists(status_path):
            with open(status_path) as f:
                daemon_status = json.load(f)
    except Exception:
        pass

    # Compute per-modality scores from latest auth event's feature vector
    # NOTE: fusion.py initializes all 32 dims to 0.5 (the default).
    # We must skip dims that are still at 0.5 — they mean "no data".
    modality_scores = {"typing": None, "cursor": None, "blink": None, "voice": None}
    try:
        recent = db.get_recent_auth_events(limit=1)
        if recent:
            fv = recent[0].get("feature_vector")
            if fv and isinstance(fv, list) and len(fv) > 0:
                DEFAULT = 0.5

                def _modality_score(dims):
                    """Average of non-default dims in 0-1 scale. None if all default."""
                    vals = [fv[i] for i in dims if i < len(fv) and abs(fv[i] - DEFAULT) > 1e-6]
                    if not vals:
                        return None
                    raw = sum(vals) / len(vals)
                    return round(max(0.0, min(1.0, raw)), 4)

                # typing: basic dims 0-3 + keyboard_raw dims 18,19,20,21
                modality_scores["typing"] = _modality_score([0, 1, 2, 3, 18, 19, 20, 21])
                # cursor: dims 4,5,6,7,14,15
                modality_scores["cursor"] = _modality_score([4, 5, 6, 7, 14, 15])
                # blink: dims 8,9
                modality_scores["blink"] = _modality_score([8, 9])
                # voice: dims 10,11,12
                modality_scores["voice"] = _modality_score([10, 11, 12])

                logger.info(f"[dashboard/live] modality_scores: {modality_scores}")
    except Exception as e:
        logger.error(f"[dashboard/live] Modality score error: {e}", exc_info=True)

    daemon_status["modality_scores"] = modality_scores

    # Monitor status
    monitor_status = {}
    if user_id and user_id in _active_monitors:
        monitor_status = _active_monitors[user_id].summary

    # Extract ensemble-specific fields for top-level access
    ensemble_data = {
        "ensemble_mode":    daemon_status.get("ensemble_mode", "unknown"),
        "pipeline_scores":  daemon_status.get("pipeline_scores", {}),
        "active_weights":   daemon_status.get("active_weights", {}),
        "trust_remaining":  daemon_status.get("trust_remaining", 1.0),
        "ema_score":        daemon_status.get("ema_score", 0.0),
        "face_detected":    daemon_status.get("face_detected", False),
        "idle_duration_sec": daemon_status.get("idle_duration_sec", 0.0),
    }

    return jsonify({
        "daemon":   daemon_status,
        "monitor":  monitor_status,
        "ensemble": ensemble_data,
        "server_time": datetime.now().isoformat(),
    })

@app.route("/api/dashboard/history", methods=["GET"])
def dashboard_history():
    """Auth event history for charts — last N events."""
    user_id = request.args.get("user_id", "")
    limit   = int(request.args.get("limit", 50))
    if not user_id:
        # Return all users' recent events
        try:
            import sqlite3
            conn = sqlite3.connect(os.path.join(ROOT, "mindprint.db"))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM auth_events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            conn.close()
            events = []
            for r in rows:
                e = dict(r)
                try: e["biometric_scores"] = json.loads(e.get("biometric_scores") or "{}")
                except: e["biometric_scores"] = {}
                events.append(e)
            return jsonify({"events": events})
        except Exception as ex:
            return jsonify({"events": [], "error": str(ex)})
    history = db.get_user_auth_history(user_id, limit=limit)
    return jsonify({"events": history})

@app.route("/api/dashboard/users", methods=["GET"])
def dashboard_users():
    """List all enrolled users with basic stats."""
    try:
        users = db.list_users()
        result = []
        for uid in users:
            row = db.get_latest_profile(uid)
            hist = db.get_user_auth_history(uid, limit=20)
            scores = [h["confidence"] for h in hist if h.get("confidence")]
            result.append({
                "user_id":      uid,
                "sample_count": row["sample_count"] if row else 0,
                "avg_score":    round(float(np.mean(scores)) * 100, 1) if scores else 0,
                "last_login":   hist[0]["timestamp"] if hist else None,
                "total_auths":  len(hist),
            })
        return jsonify({"users": result})
    except Exception as e:
        return jsonify({"users": [], "error": str(e)})

# ── Quantum Attack Demo ───────────────────────────────────────────────────────

@app.route("/quantum-demo")
def quantum_demo_page():
    return render_template("quantum_demo.html")

# ── Demo Mode API (Impostor Detection Demo) ───────────────────────────────────

@app.route("/demo")
def demo_page():
    return render_template("demo.html")

@app.route("/api/demo/score", methods=["POST"])
def demo_score():
    """
    Score a typing sample against a user's profile.
    Used by demo mode — returns detailed breakdown for visualization.
    """
    try:
        data       = request.json
        user_id    = data.get("user_id", "")
        typing     = data.get("typing")
        cursor     = data.get("cursor")
        keyboard_raw = data.get("keyboard_raw")  # dwell/flight/bigrams if available
        is_impostor  = data.get("is_impostor", False)  # hint for demo logging only

        if not user_id:
            return jsonify({"success": False, "message": "user_id required"}), 400

        mindprint = _get_or_load_mindprint(user_id)
        fv = extract_features(
            typing=typing,
            cursor=cursor,
            keyboard_raw=keyboard_raw,
        )

        score      = mindprint.score(fv)
        score_pct  = round(score * 100, 1)
        threshold  = AUTH_THRESHOLD * 100
        passed     = score >= AUTH_THRESHOLD

        # Per-component breakdown using active mask info
        components = {}
        if typing:
            wpm = typing.get("wpm", 0)
            acc = typing.get("accuracy", 0)
            components["typing_wpm"]      = round(wpm, 1)
            components["typing_accuracy"] = round(acc, 1)
        if cursor:
            components["cursor_avg_speed"] = round(cursor.get("avg_speed", 0), 1)
        if keyboard_raw:
            dwells  = keyboard_raw.get("dwell_times", [])
            flights = keyboard_raw.get("flight_times", [])
            if dwells:
                import numpy as _np
                components["dwell_mean_ms"]  = round(float(_np.mean(dwells)), 1)
                components["dwell_std_ms"]   = round(float(_np.std(dwells)), 1)
            if flights:
                components["flight_mean_ms"] = round(float(_np.mean(flights)), 1)
                components["flight_std_ms"]  = round(float(_np.std(flights)), 1)

        # Risk level for demo
        if score_pct >= 70:
            risk = "LOW"
            risk_color = "green"
        elif score_pct >= 52:
            risk = "MEDIUM"
            risk_color = "yellow"
        else:
            risk = "HIGH"
            risk_color = "red"

        db.log_auth_event(
            user_id=user_id,
            session_id=data.get("session_id", "demo"),
            state="demo_pass" if passed else "demo_fail",
            confidence=score,
            success=passed,
            context="demo",
            feature_vector=fv.tolist(),
        )

        return jsonify({
            "success":     True,
            "score":       score_pct,
            "threshold":   threshold,
            "passed":      passed,
            "risk":        risk,
            "risk_color":  risk_color,
            "components":  components,
            "is_impostor": is_impostor,
            "verdict":     "IDENTITY CONFIRMED" if passed else "IMPOSTOR DETECTED",
        })

    except Exception as e:
        logger.exception(f"Demo score error: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/demo/users", methods=["GET"])
def demo_users():
    """Return list of enrolled users for demo dropdown."""
    try:
        users = db.list_users()
        return jsonify({"users": users})
    except Exception as e:
        return jsonify({"users": [], "error": str(e)})