"""
MindPrint X — ML-KEM-1024 Key Encapsulation (NIST FIPS 203)
liboqs 0.15.0 compatible — does NOT set .secret_key directly (API changed).
Falls back to X25519+HKDF if liboqs unavailable.
"""
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

OQS_AVAILABLE = False
ALGORITHM_NAME = None

try:
    import oqs
    for _alg in ["ML-KEM-1024", "Kyber1024"]:
        try:
            with oqs.KeyEncapsulation(_alg) as _test:
                _pub = _test.generate_keypair()
                _ct, _ss = _test.encap_secret(_pub)
            OQS_AVAILABLE = True
            ALGORITHM_NAME = _alg
            logger.info(f"liboqs verified — {_alg} active (QUANTUM SAFE / FIPS 203)")
            break
        except Exception as _e:
            logger.debug(f"{_alg} not available: {_e}")
            continue
    if not OQS_AVAILABLE:
        logger.warning("oqs present but no ML-KEM/Kyber algorithm found — using X25519 fallback")
except ImportError:
    logger.warning("oqs not installed — using X25519 classical fallback")
except Exception as e:
    logger.warning(f"oqs not functional ({e}) — using X25519 classical fallback")


class KyberKEM:
    """NIST FIPS 203 ML-KEM-1024. Falls back to X25519+HKDF."""

    def generate_keypair(self) -> Tuple[bytes, bytes]:
        if OQS_AVAILABLE:
            with oqs.KeyEncapsulation(ALGORITHM_NAME) as kem:
                pub = kem.generate_keypair()
                sec = kem.export_secret_key()
            return pub, sec
        return self._fb_generate()

    def encapsulate(self, public_key: bytes) -> Tuple[bytes, bytes]:
        if OQS_AVAILABLE:
            with oqs.KeyEncapsulation(ALGORITHM_NAME) as kem:
                ct, ss = kem.encap_secret(public_key)
            return ct, ss
        return self._fb_encapsulate(public_key)

    def decapsulate(self, secret_key: bytes, ciphertext: bytes) -> bytes:
        if OQS_AVAILABLE:
            # liboqs 0.15: pass secret_key to constructor, NOT .secret_key attribute
            with oqs.KeyEncapsulation(ALGORITHM_NAME, secret_key) as kem:
                return kem.decap_secret(ciphertext)
        return self._fb_decapsulate(secret_key, ciphertext)

    @property
    def is_quantum_safe(self) -> bool:
        return OQS_AVAILABLE

    @property
    def algorithm(self) -> str:
        return ALGORITHM_NAME if OQS_AVAILABLE else "X25519"

    def _fb_generate(self):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PublicFormat, PrivateFormat, NoEncryption)
        priv = X25519PrivateKey.generate()
        pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        sec = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        return pub, sec

    def _fb_encapsulate(self, public_key: bytes):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        eph = X25519PrivateKey.generate()
        shared = eph.exchange(X25519PublicKey.from_public_bytes(public_key))
        ss = HKDF(algorithm=hashes.SHA256(), length=32,
                  salt=None, info=b"mindprint-kem").derive(shared)
        ct = eph.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return ct, ss

    def _fb_decapsulate(self, secret_key: bytes, ciphertext: bytes):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        from cryptography.hazmat.primitives import hashes
        shared = X25519PrivateKey.from_private_bytes(secret_key).exchange(
            X25519PublicKey.from_public_bytes(ciphertext))
        return HKDF(algorithm=hashes.SHA256(), length=32,
                    salt=None, info=b"mindprint-kem").derive(shared)