"""
MindPrint X — Enhanced Feature Extraction (Sprint 1)
======================================================
32-dimensional feature vector with context-aware normalization.

NEW vs old 14-dim version:
  - Dwell time per key (how long held) — more identity-unique than WPM
  - Flight time between keys — captures rhythm signature
  - Key bigram timing (e.g. 't'→'h' gap when typing 'the')
  - Mouse micro-tremor (involuntary hand vibration — hard to fake)
  - Mouse acceleration signature
  - Scroll behavior (speed + rhythm)
  - Context mode (focused/casual/browsing) — stops LeetCode vs chat confusion
  - Pause frequency (thinking pauses are identity-specific)
  - Rhythm consistency score
"""
import numpy as np
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)
FEATURE_DIM = 32

# Context mode values
CONTEXT_MODES = {"focused": 0.0, "casual": 0.5, "browsing": 0.75, "unknown": 1.0}
FOCUSED_APPS  = {"code","pycharm","vscode","vim","notepad","word","leetcode",
                 "eclipse","intellij","sublime","atom","jupyter","spyder"}
CASUAL_APPS   = {"whatsapp","telegram","discord","slack","twitter","instagram",
                 "facebook","messenger","teams","gmail","snapchat"}
BROWSING_APPS = {"chrome","firefox","edge","safari","opera","brave"}

_N = {
    "wpm_max":       150.0,
    "cursor_max":    10000.0,
    "pitch_min":     50.0,  "pitch_max":  400.0,
    "tempo_min":     60.0,  "tempo_max":  200.0,
    "blink_max":     60.0,  "blink_dur":  400.0,
    "dwell_max":     300.0,
    "flight_max":    500.0,
    "bigram_max":    400.0,
    "tremor_max":    5.0,
    "scroll_max":    2000.0,
    "accel_max":     50000.0,
}


def detect_context(active_window: str = "") -> float:
    """Classify active window into context mode score [0=focused .. 1=unknown]."""
    if not active_window:
        return CONTEXT_MODES["unknown"]
    w = active_window.lower()
    for app in FOCUSED_APPS:
        if app in w: return CONTEXT_MODES["focused"]
    for app in CASUAL_APPS:
        if app in w: return CONTEXT_MODES["casual"]
    for app in BROWSING_APPS:
        if app in w: return CONTEXT_MODES["browsing"]
    return CONTEXT_MODES["unknown"]


def extract_features(
    typing:        Optional[Dict] = None,
    cursor:        Optional[Dict] = None,
    blink:         Optional[Dict] = None,
    voice:         Optional[Dict] = None,
    keyboard_raw:  Optional[Dict] = None,
    mouse_raw:     Optional[Dict] = None,
    scroll_raw:    Optional[Dict] = None,
    active_window: str = "",
) -> np.ndarray:
    """
    Returns 32-dim float64 array normalized to ~[0,1].

    Basic inputs (same as before):
      typing:  {wpm, accuracy, errors, keystrokes, time_taken}
      cursor:  {avg_speed, max_speed, movements, hover_time, duration, direction_changes}
      blink:   {blinks_per_min, avg_blink_duration}
      voice:   {pitch_avg, energy_avg, tempo}

    Enhanced inputs (new):
      keyboard_raw: {dwell_times:[ms], flight_times:[ms],
                     bigram_times:{pair:[ms]},
                     error_correction_ms:float, pauses_per_min:float}
      mouse_raw:    {positions:[(x,y,t)], speeds:[px/s]}
      scroll_raw:   {speeds:[px/s], events:int}
      active_window: title string of active OS window
    """
    f = np.full(FEATURE_DIM, 0.5, dtype=np.float64)

    # [0-3] Typing basics
    if typing:
        wpm  = float(typing.get("wpm", 0))
        acc  = float(typing.get("accuracy", 0))
        err  = int(typing.get("errors", 0))
        ks   = max(int(typing.get("keystrokes", 1)), 1)
        tt   = max(float(typing.get("time_taken", 1)), 0.1)
        f[0] = np.clip(wpm / _N["wpm_max"], 0, 1)
        f[1] = np.clip(acc / 100.0, 0, 1)
        f[2] = np.clip(err / ks, 0, 1)
        f[3] = np.clip((ks / tt) / 15.0, 0, 1)

    # [4-7, 14] Cursor
    if cursor:
        dur  = max(float(cursor.get("duration", 1)), 1.0)
        f[4]  = np.clip(float(cursor.get("avg_speed", 0)) / _N["cursor_max"], 0, 1)
        f[5]  = np.clip(float(cursor.get("max_speed", 0)) / _N["cursor_max"], 0, 1)
        f[6]  = np.clip(int(cursor.get("movements", 0)) / (dur * 20.0), 0, 1)
        f[7]  = np.clip(float(cursor.get("hover_time", 0)) / dur, 0, 1)
        f[14] = np.clip(int(cursor.get("direction_changes", 0)) / (dur * 5.0), 0, 1)

    # [8-9] Blink
    if blink:
        f[8] = np.clip(float(blink.get("blinks_per_min", 0)) / _N["blink_max"], 0, 1)
        f[9] = np.clip(float(blink.get("avg_blink_duration", 150)) / _N["blink_dur"], 0, 1)

    # [10-12] Voice
    if voice:
        pitch = float(voice.get("pitch_avg", 0))
        if pitch > 0:
            f[10] = np.clip((pitch - _N["pitch_min"]) /
                            (_N["pitch_max"] - _N["pitch_min"]), 0, 1)
        f[11] = np.clip(float(voice.get("energy_avg", 0)), 0, 1)
        tempo = float(voice.get("tempo", 0))
        if tempo > 0:
            f[12] = np.clip((tempo - _N["tempo_min"]) /
                            (_N["tempo_max"] - _N["tempo_min"]), 0, 1)

    # [13] Modality mask
    f[13] = ((1 if typing else 0)*8 + (1 if cursor else 0)*4 +
             (1 if blink  else 0)*2 + (1 if voice  else 0)*1) / 15.0

    # [15, 24-25] Mouse micro-tremor + acceleration
    if mouse_raw:
        positions = mouse_raw.get("positions", [])
        speeds    = mouse_raw.get("speeds", [])
        if len(positions) >= 5:
            xs = np.array([p[0] for p in positions], dtype=float)
            ys = np.array([p[1] for p in positions], dtype=float)
            try:
                xs_s = np.convolve(xs, np.ones(3)/3, mode='valid')
                ys_s = np.convolve(ys, np.ones(3)/3, mode='valid')
                n = min(len(xs_s), len(xs)-1)
                tremor = float(np.mean(np.sqrt(
                    (xs[1:n+1]-xs_s[:n])**2 + (ys[1:n+1]-ys_s[:n])**2)))
                f[15] = np.clip(tremor / _N["tremor_max"], 0, 1)
                f[24] = f[15]
            except Exception:
                pass
        if len(speeds) >= 2:
            sp = np.array(speeds, dtype=float)
            f[25] = np.clip(float(np.mean(np.abs(np.diff(sp)))) / _N["accel_max"], 0, 1)

    # [16-17] Scroll
    if scroll_raw:
        spds = scroll_raw.get("speeds", [])
        if spds:
            spd_arr = np.array(spds, dtype=float)
            f[16] = np.clip(float(np.mean(spd_arr)) / _N["scroll_max"], 0, 1)
            cv    = float(np.std(spd_arr)) / (float(np.mean(spd_arr)) + 1e-8)
            f[17] = np.clip(1.0 - cv, 0, 1)

    # [18-23, 28-30] Keyboard raw
    if keyboard_raw:
        dwell   = np.array(keyboard_raw.get("dwell_times", []), dtype=float)
        flight  = np.array(keyboard_raw.get("flight_times", []), dtype=float)
        bigrams = keyboard_raw.get("bigram_times", {})

        if len(dwell) > 0:
            f[18] = np.clip(float(np.mean(dwell)) / _N["dwell_max"], 0, 1)
            f[19] = np.clip(float(np.std(dwell))  / _N["dwell_max"], 0, 1)
        if len(flight) > 0:
            f[20] = np.clip(float(np.mean(flight)) / _N["flight_max"], 0, 1)
            f[21] = np.clip(float(np.std(flight))  / _N["flight_max"], 0, 1)
            iki_std = float(np.std(flight)) if len(flight) > 1 else 0.0
            f[30] = np.clip(1.0 - iki_std / _N["flight_max"], 0, 1)

        if bigrams:
            all_bg = []
            for v in bigrams.values(): all_bg.extend(v)
            if all_bg:
                bg = np.array(all_bg, dtype=float)
                f[22] = np.clip(float(np.mean(bg)) / _N["bigram_max"], 0, 1)
                f[23] = np.clip(float(np.std(bg))  / _N["bigram_max"], 0, 1)

        ec_ms = float(keyboard_raw.get("error_correction_ms", 300))
        f[28] = np.clip(1.0 - ec_ms / 1000.0, 0, 1)
        f[29] = np.clip(float(keyboard_raw.get("pauses_per_min", 0)) / 20.0, 0, 1)

    # [26] Context mode
    f[26] = detect_context(active_window)

    # [27] Activity density
    active = sum([
        1 if typing      and typing.get("keystrokes", 0) > 10 else 0,
        1 if cursor      and cursor.get("movements", 0) > 20  else 0,
        1 if scroll_raw  and scroll_raw.get("events", 0) > 5  else 0,
        1 if keyboard_raw and len(keyboard_raw.get("dwell_times",[])) > 5 else 0,
    ])
    f[27] = active / 4.0

    # ── Voice MFCC Injection (non-destructive) ─────────────────────────────
    # Keyboard_raw owns f[18-23, 28-30].  Voice MFCC+pitch fill ONLY the
    # free slots: f[24-25] (if not used by mouse), f[26] (context — keep),
    # f[27] (density — keep), f[31] (pitch).
    #
    # SAFE voice-only slots (guaranteed no collision): f[31]
    # Conditionally safe: f[24], f[25] (only if mouse_raw didn't set them).
    #
    # We store a compact voice summary instead of the full 13 MFCCs to
    # avoid stomping keyboard timing features that are critical for the
    # enrollment↔daemon score alignment.
    _KB_SLOTS = {18, 19, 20, 21, 22, 23, 28, 29, 30}
    if voice:
        mfccs = voice.get("mfcc_mean", [])
        pitch = float(voice.get("avg_pitch", 0.0))
        if mfccs and len(mfccs) >= 13:
            # Compress 13 MFCCs → 2 summary features (mean + std of all coeffs)
            mfcc_arr = np.array(mfccs[:13], dtype=float)
            mfcc_mean_norm = np.clip((float(np.mean(mfcc_arr)) + 200) / 400.0, 0, 1)
            mfcc_std_norm  = np.clip(float(np.std(mfcc_arr)) / 100.0, 0, 1)
            # Write ONLY to slots not owned by keyboard_raw or mouse_raw
            if f[24] == 0.5:  # untouched by mouse_raw
                f[24] = mfcc_mean_norm
            if f[25] == 0.5:  # untouched by mouse_raw
                f[25] = mfcc_std_norm
        if pitch > 0:
            f[31] = np.clip((pitch - _N["pitch_min"]) / (_N["pitch_max"] - _N["pitch_min"]), 0.0, 1.0)
        else:
            f[31] = 0.0
    else:
        # Zero out ONLY voice-owned slots — NEVER touch keyboard_raw slots
        for s in (24, 25, 31):
            if s not in _KB_SLOTS:
                f[s] = 0.0

    return f


def build_feature_labels() -> List[str]:
    return [
        "typing_wpm","typing_accuracy","typing_error_rate","typing_chars_per_sec",
        "cursor_avg_speed","cursor_max_speed","cursor_movement_density","cursor_hover_ratio",
        "blink_rate","blink_duration","voice_pitch","voice_energy","voice_tempo",
        "modality_mask","cursor_direction_changes","cursor_micro_tremor",
        "scroll_speed","scroll_rhythm",
        "dwell_mean","dwell_std","flight_mean","flight_std","bigram_mean","bigram_std",
        "mfcc_summary_mean","mfcc_summary_std","context_mode","activity_density",
        "error_correction_speed","pause_frequency","rhythm_consistency","voice_pitch_norm",
    ]

# Backward-compat: old callers that only pass 4 args still work
extract_features_legacy = extract_features