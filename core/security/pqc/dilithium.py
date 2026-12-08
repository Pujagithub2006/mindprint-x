"""
MindPrint X — ML-DSA-65 Digital Signatures (NIST FIPS 204)
liboqs 0.15.0 compatible — does NOT set .secret_key directly (API changed).
Falls back to Ed25519 if liboqs unavailable.
"""
import json
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

OQS_AVAILABLE = False
ALGORITHM_NAME = None

try:
    import oqs
    for _alg in ["ML-DSA-65", "Dilithium3"]:
        try:
            with oqs.Signature(_alg) as _test:
                _pub = _test.generate_keypair()
                _sig = _test.sign(b"mindprint-test")
                assert _test.verify(b"mindprint-test", _sig, _pub)
            OQS_AVAILABLE = True
            ALGORITHM_NAME = _alg
            logger.info(f"liboqs verified — {_alg} active (QUANTUM SAFE / FIPS 204)")
            break
        except Exception as _e:
            logger.debug(f"{_alg} not available: {_e}")
            continue
    if not OQS_AVAILABLE:
        logger.warning("oqs present but no ML-DSA/Dilithium algorithm — using Ed25519 fallback")
except ImportError:
    logger.warning("oqs not installed — using Ed25519 classical fallback")
except Exception as e:
    logger.warning(f"oqs not functional ({e}) — using Ed25519 classical fallback")


class DilithiumSigner:
    """NIST FIPS 204 ML-DSA-65. Falls back to Ed25519."""

    def generate_keypair(self) -> Tuple[bytes, bytes]:
        if OQS_AVAILABLE:
            with oqs.Signature(ALGORITHM_NAME) as sig:
                pub = sig.generate_keypair()
                sec = sig.export_secret_key()
            return pub, sec
        return self._fb_generate()

    def sign(self, message: bytes, secret_key: bytes) -> bytes:
        if OQS_AVAILABLE:
            # liboqs 0.15: pass secret_key to constructor, NOT .secret_key attribute
            with oqs.Signature(ALGORITHM_NAME, secret_key) as sig:
                return sig.sign(message)
        return self._fb_sign(message, secret_key)

    def verify(self, message: bytes, signature: bytes, public_key: bytes) -> bool:
        try:
            if OQS_AVAILABLE:
                with oqs.Signature(ALGORITHM_NAME) as sig:
                    return sig.verify(message, signature, public_key)
            return self._fb_verify(message, signature, public_key)
        except Exception:
            return False

    def sign_dict(self, data: dict, secret_key: bytes) -> bytes:
        msg = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
        return self.sign(msg, secret_key)

    def verify_dict(self, data: dict, signature: bytes, public_key: bytes) -> bool:
        msg = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
        return self.verify(msg, signature, public_key)

    @property
    def is_quantum_safe(self) -> bool:
        return OQS_AVAILABLE

    @property
    def algorithm(self) -> str:
        return ALGORITHM_NAME if OQS_AVAILABLE else "Ed25519"

    def _fb_generate(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PublicFormat, PrivateFormat, NoEncryption)
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        sec = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        return pub, sec

    def _fb_sign(self, message: bytes, secret_key: bytes) -> bytes:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        return Ed25519PrivateKey.from_private_bytes(secret_key).sign(message)

    def _fb_verify(self, message: bytes, signature: bytes, public_key: bytes) -> bool:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
            return True
        except Exception:
            return False