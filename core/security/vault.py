"""
MindPrint X — Profile Vault
Hybrid encryption: Kyber1024 KEM → AES-256-GCM + Dilithium3 signature.
Every profile is encrypted AND signed before touching disk.
"""
import os
import json
import logging
from typing import Dict, Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from core.security.pqc.kyber import KyberKEM
from core.security.pqc.dilithium import DilithiumSigner

logger = logging.getLogger(__name__)


class ProfileVault:
    VERSION = 1

    def __init__(self):
        self.kem = KyberKEM()
        self.signer = DilithiumSigner()

    def generate_user_keys(self) -> Dict[str, bytes]:
        kpub, ksec = self.kem.generate_keypair()
        dpub, dsec = self.signer.generate_keypair()
        return {"kyber_public": kpub, "kyber_secret": ksec,
                "dilithium_public": dpub, "dilithium_secret": dsec}

    def seal(self, profile_data: Dict, kyber_public_key: bytes,
             dilithium_secret_key: bytes) -> Dict[str, str]:
        # 1. KEM → shared secret
        ct_kem, shared_secret = self.kem.encapsulate(kyber_public_key)
        # 2. AES-256-GCM encrypt
        aes_key = shared_secret[:32]
        nonce = os.urandom(12)
        aesgcm = AESGCM(aes_key)
        plaintext = json.dumps(profile_data, separators=(',', ':')).encode()
        encrypted = aesgcm.encrypt(nonce, plaintext, None)
        # 3. Build blob
        blob = {
            "kem_ciphertext": ct_kem.hex(),
            "nonce": nonce.hex(),
            "encrypted_data": encrypted.hex(),
            "algorithm": "Kyber1024+AES256GCM+Dilithium3",
            "version": self.VERSION,
        }
        # 4. Sign the blob
        blob["signature"] = self.signer.sign_dict(blob, dilithium_secret_key).hex()
        return blob

    def unseal(self, sealed: Dict, kyber_secret_key: bytes,
               dilithium_public_key: bytes) -> Dict:
        # 1. Verify signature first
        blob_to_verify = {k: v for k, v in sealed.items() if k != "signature"}
        sig = bytes.fromhex(sealed["signature"])
        if not self.signer.verify_dict(blob_to_verify, sig, dilithium_public_key):
            raise ValueError("Profile signature invalid — possible tampering detected!")
        # 2. KEM decapsulate
        ct_kem = bytes.fromhex(sealed["kem_ciphertext"])
        shared_secret = self.kem.decapsulate(kyber_secret_key, ct_kem)
        # 3. AES-256-GCM decrypt
        aes_key = shared_secret[:32]
        nonce = bytes.fromhex(sealed["nonce"])
        encrypted = bytes.fromhex(sealed["encrypted_data"])
        plaintext = AESGCM(aes_key).decrypt(nonce, encrypted, None)
        return json.loads(plaintext.decode())

    def is_quantum_safe(self) -> bool:
        return self.kem.is_quantum_safe and self.signer.is_quantum_safe