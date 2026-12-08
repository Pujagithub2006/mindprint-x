
# MindPrint X 🔐

**Continuous Zero-Trust Behavioral Authentication with Post-Quantum Cryptography**

Version 7.0 — Enterprise Prototype

---

## What Is MindPrint X?

MindPrint X shifts endpoint security from "Point-in-Time" to **Continuous Zero-Trust**. It authenticates users by recognizing *how* they interact with a computer — their typing rhythm, mouse movement style, blink patterns, and facial geometry — rather than relying on static passwords that are useless the moment a user steps away from an unlocked machine.

If an unauthorized user assumes control of an unlocked session, the system detects the behavioral anomaly via machine learning and enforces an immediate, **Fail-Closed operating system lock**.

**Target Environments:** Corporate workstations, defense networks, secure facilities, and any environment where frictionless, hardware-free biometric security is required.

---

## How It Works

### 1. Enrollment (The Baseline)

The user interacts naturally with the system. The background daemon silently records:

* **Keystroke Dynamics:** Flight times, dwell times, and typing rhythms.
* **Cursor Vectors:** Mouse acceleration, velocity curves, and click cadences.
* **Liveness Tracking:** Facial geometry and blink rate frequency.

These metrics are fused into a dense **45-dimensional feature vector**. This data trains a **One-Class Support Vector Machine (SVM)** — creating a highly precise, mathematical boundary around the true user's unique identity.

The trained profile is **encrypted with Kyber1024** (post-quantum KEM) + **AES-256-GCM**, signed with **Dilithium3** (post-quantum signature), and stored in an SQLite database.

### 2. Continuous Monitoring & The Sliding Window

Authentication does not stop at login. A background daemon continuously evaluates the user:

* **The Micro-Collector (1s):** Compresses raw hardware interrupts into structured statistical blocks.
* **The Macro-Evaluator (30s):** Aggregates thirty 1-second blocks to form a live 45D vector, scoring it against the One-Class SVM.
* **Bounded FIFO Memory:** To prevent database bloat and "Concept Drift," the system utilizes a strict sliding window capped at **150 biometric vectors**. This gives the model a rolling temporal memory of exactly 75 minutes, ensuring hyper-relevant accuracy while keeping Post-Quantum decryption instantaneous.

### 3. Dual-Threshold Hysteresis (Anti-Poisoning)

If behavior changes suddenly, the system utilizes a Dual-Threshold logic to prevent the baseline from absorbing impostor data:

* **Buffer Zone:** If the confidence score drops slightly (e.g., user fatigue), the system enters a degraded state without locking.
* **Threat Detected:** If the score drops below the absolute threshold, the anomalous data is mathematically rejected, and the system **LOCKS** the Windows session instantly.

---

## Team & Contributions

MindPrint X was developed by a 4-person hackathon team, with strictly delineated roles between engineering and product strategy:

* **Yash Kalaskar — Lead Engineer & Systems Architect:** Sole developer of the MindPrint X codebase. Architected and wrote 100% of the software, including the Continuous Authentication daemon, the One-Class SVM machine learning pipeline, the Dual-Threshold Hysteresis logic, and the Post-Quantum Cryptography (PQC) integrations, with system design, research and presentation support.
* **Puja Nikam — Lead Product Strategist:** Directed the problem-solution mapping, conceptual system design, competitive research, architectural diagramming, and final presentation strategy.
* **Atharv Dubal — Project and presentation support.
* **Shloka Pampattiwar — Project and presentation support.

**Intellectual Property Notice:** The conceptual framework and product design were co-architected by the Lead Engineer and Lead Product Strategist. However, all source code, mathematical modeling, and technical implementations within this repository are the exclusive intellectual property of the Lead Engineer.

---

## Core Architecture

```text
mindprint_x/
│
├── core/                           ← Pure Python, Zero-Trust Engine
│   ├── behavioral/
│   │   ├── features/fusion.py      ← Raw data → 45D feature vector
│   │   └── models/
│   │       ├── profile.py          ← MindPrint (OneClassSVM + Bounded FIFO)
│   │       └── continuous.py       ← Auth state machine & Hysteresis
│   └── security/
│       ├── pqc/
│       │   ├── kyber.py            ← Kyber1024 KEM (ML-KEM / FIPS 203)
│       │   └── dilithium.py        ← Dilithium3 signatures (ML-DSA / FIPS 204)
│       └── vault.py                ← Hybrid encrypt/decrypt profiles
│
├── api/server.py                   ← Flask (Thin HTTP adapter / Master Dashboard)
├── daemon/service.py               ← Background hardware monitoring service
├── storage/db.py                   ← SQLite (Encrypted baseline storage)
│
├── deploy/
│   ├── systemd/mindprint.service   ← Linux autostart
│   └── macos/com.mindprint.x.daemon.plist
│
└── templates/                      ← HTML Dashboard

```

---

## Post-Quantum Cryptography Details

MindPrint X utilizes **NIST-standardized post-quantum algorithms** (Finalized August 2024) to future-proof biometric profiles against cryptographically relevant quantum computers.

### Kyber1024 (FIPS 203 — ML-KEM)

* **Role:** Encrypting behavioral profiles at rest.
* **Pattern:** KEM → shared secret → AES-256-GCM (Hybrid Encryption).
* **Security:** Level 5 (Equivalent to AES-256).

### Dilithium3 (FIPS 204 — ML-DSA)

* **Role:** Signing profile data before storage.
* **Protection:** Prevents offline database tampering and profile substitution attacks.
* **Security:** Level 3 (128-bit quantum security).

---

## Future Enterprise Scope (Architecture Ready)

While this repository represents the functional prototype, the architecture is designed to support Ring-0 and hardware-level integrations for corporate deployment:

1. **TPM 2.0 Hardware Binding:** PQC decryption keys bound directly to the motherboard's Trusted Platform Module to prevent off-device decryption.
2. **Indestructible Database Locks:** Daemon elevation to a `SYSTEM`-level Windows Service utilizing `FILE_SHARE_NONE` Win32 API calls, rendering `mindprint.db` completely undeletable by standard users or malware.
3. **Active Incident Response:** Remote webhook notifications and dynamic Honeypot workspace generation upon threat detection.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt

```

### 2. Install Post-Quantum Crypto (Required for full security)

*Install liboqs C library first — see [https://github.com/open-quantum-safe/liboqs*](https://github.com/open-quantum-safe/liboqs)

```bash
pip install liboqs-python

```

### 3. Run the Engine

```bash
cd mindprint_x
python api/server.py

```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to view the Master Security Dashboard.

---

## Privacy & Licensing

* Raw keystrokes are **never stored** — only extracted statistical features (WPM, flight times, accuracy).
* Behavioral data is **encrypted before writing to disk**.
* Licensed under **GNU GPLv3**. External use requires attribution to the Lead Architect and adherence to copyleft open-source provisions.