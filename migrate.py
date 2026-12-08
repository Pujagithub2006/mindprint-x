"""
MindPrint X — Migration Tool
Imports old user_profiles.json into the encrypted SQLite database.

Usage:
  python migrate.py                                    # auto-finds user_profiles.json
  python migrate.py --profiles user_profiles.json      # explicit path
  python migrate.py --profiles "D:\path\to\user_profiles.json"
"""
import sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import argparse, json, logging
import numpy as np
from datetime import datetime

from core.security.vault import ProfileVault
from core.behavioral.models.profile import MindPrint
from core.behavioral.features.fusion import extract_features
from storage.db import Database

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def find_profiles_file(given_path: str) -> str:
    """Search for user_profiles.json in likely locations."""
    candidates = [
        given_path,
        os.path.join(ROOT, given_path),
        os.path.join(ROOT, "user_profiles.json"),
        os.path.join(os.path.dirname(ROOT), "user_profiles.json"),
        os.path.join(os.getcwd(), "user_profiles.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def run(profiles_path: str, db_path: str):
    db = Database(db_path)
    vault = ProfileVault()

    pqc_label = "✓ Kyber1024+Dilithium3 (QUANTUM SAFE)" if vault.is_quantum_safe() \
                else "⚠ Classical (X25519+Ed25519) — oqs not installed"
    print(f"\nPQC  : {pqc_label}")

    # Find the profiles file
    found = find_profiles_file(profiles_path)
    if not found:
        print(f"\nERROR: Could not find user_profiles.json")
        print(f"  Searched in:")
        print(f"    {ROOT}\\user_profiles.json")
        print(f"    {os.path.dirname(ROOT)}\\user_profiles.json")
        print(f"    {os.getcwd()}\\user_profiles.json")
        print(f"\nFix: Copy user_profiles.json into: {ROOT}")
        print(f"Then run: python migrate.py")
        return

    print(f"Source: {found}")
    print(f"Target: {os.path.abspath(db_path)}\n")

    with open(found) as f:
        old = json.load(f)

    migrated = 0
    skipped  = 0
    for uid, profile in old.items():
        if db.user_exists(uid):
            print(f"  SKIP {uid} — already in database")
            skipped += 1
            continue

        bio = profile.get("biometrics", {})
        fv  = extract_features(
            typing=bio.get("typing"),
            cursor=bio.get("cursor"),
            blink =bio.get("blink"),
            voice =bio.get("voice"),
        )

        # Make 5 slightly-varied copies to bootstrap the OneClassSVM
        vectors = [
            np.clip(fv + np.random.normal(0, 0.02, fv.shape), 0.0, 1.0)
            for _ in range(5)
        ]

        mp = MindPrint(uid)
        mp.created_at = profile.get("created_at", datetime.utcnow().isoformat())
        mp.enroll(vectors)

        keys   = vault.generate_user_keys()
        sealed = vault.seal(mp.to_dict(), keys["kyber_public"], keys["dilithium_secret"])

        db.create_user(uid,
                       keys["kyber_public"],  keys["kyber_secret"],
                       keys["dilithium_public"], keys["dilithium_secret"])
        db.save_profile(uid, sealed, 5)
        print(f"  ✓  Migrated: {uid}")
        migrated += 1

    print(f"\nDone — {migrated} migrated, {skipped} skipped.")
    if migrated > 0:
        print(f"Run: python run.py   →   http://127.0.0.1:5000/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MindPrint X Migration Tool")
    p.add_argument("--profiles", default="user_profiles.json",
                   help="Path to old user_profiles.json")
    p.add_argument("--db", default=os.path.join(ROOT, "mindprint.db"),
                   help="Target database path")
    args = p.parse_args()
    run(args.profiles, args.db)