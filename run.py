"""
MindPrint X — Universal Launcher
Usage:
  python run.py              → start server
  python run.py migrate      → migrate old JSON data
  python run.py daemon       → background monitoring
"""
import sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path: sys.path.insert(0, ROOT)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "server"

    if cmd == "migrate":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        import migrate; migrate.run(
            sys.argv[1] if len(sys.argv) > 1 else "user_profiles.json",
            "mindprint.db"
        )

    elif cmd == "daemon":
        from daemon.service import MindPrintDaemon
        MindPrintDaemon().start()

    else:
        from api.server import app, vault
        import os
        print("\n" + "="*60)
        print(" MindPrint X — Starting")
        print(f" PQC: {'✓ Quantum-Safe' if vault.is_quantum_safe() else '⚠ Classical fallback'}")
        print(" URL: http://127.0.0.1:5000/")
        print("="*60 + "\n")
        app.run(debug=False, host="127.0.0.1", port=5000)


if __name__ == "__main__":
    main()