"""Primitives de sécurité : hachage de mots de passe, TOTP et jetons de session.

Aucune dépendance externe n'est requise : PBKDF2-HMAC-SHA256 pour les mots de passe
et une implémentation RFC 6238 pour le MFA (TOTP). Les secrets ne sont jamais
journalisés et les comparaisons sensibles utilisent `hmac.compare_digest`.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import struct
import time
from urllib.parse import quote

PBKDF2_ITERATIONS = 260_000
TOTP_STEP = 30
TOTP_DIGITS = 6
SESSION_HOURS = 8
MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 15

_PASSWORD_MIN = 10


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


# ---------------------------------------------------------------------------
# Mots de passe
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    """Retourne un hash PBKDF2 salé, au format `pbkdf2_sha256$iterations$salt$hash`."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        algorithm, iterations, salt, expected = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), _unb64(salt), int(iterations)
        )
        return hmac.compare_digest(_b64(digest), expected)
    except (ValueError, TypeError):
        return False


def password_policy_errors(password: str) -> list[str]:
    """Politique minimale : longueur, majuscule, minuscule, chiffre et symbole."""
    errors = []
    if len(password or "") < _PASSWORD_MIN:
        errors.append(f"au moins {_PASSWORD_MIN} caractères")
    if not re.search(r"[A-Z]", password or ""):
        errors.append("une majuscule")
    if not re.search(r"[a-z]", password or ""):
        errors.append("une minuscule")
    if not re.search(r"\d", password or ""):
        errors.append("un chiffre")
    if not re.search(r"[^A-Za-z0-9]", password or ""):
        errors.append("un symbole")
    return errors


def strong_password(password: str) -> bool:
    return not password_policy_errors(password)


def new_temporary_password() -> str:
    """Mot de passe temporaire conforme à la politique, à communiquer hors application."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%&*"
    while True:
        candidate = "".join(secrets.choice(alphabet) for _ in range(16))
        if strong_password(candidate):
            return candidate


# ---------------------------------------------------------------------------
# TOTP / MFA
# ---------------------------------------------------------------------------
def generate_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _totp_key(secret: str) -> bytes:
    padding = "=" * (-len(secret) % 8)
    return base64.b32decode(secret.upper() + padding)


def totp_code(secret: str, for_time: float | None = None, step: int = TOTP_STEP,
              digits: int = TOTP_DIGITS) -> str:
    counter = int((time.time() if for_time is None else for_time) // step)
    message = struct.pack(">Q", counter)
    digest = hmac.new(_totp_key(secret), message, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    value = struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF
    return str(value % (10 ** digits)).zfill(digits)


def verify_totp(secret: str, code: str, window: int = 1,
                last_step: int | None = None) -> tuple[bool, int | None]:
    """Vérifie un code TOTP. Retourne (valide, pas de temps consommé).

    `last_step` empêche la réutilisation d'un même code (protection rejeu).
    """
    code = (code or "").strip().replace(" ", "")
    if not secret or not code.isdigit():
        return False, None
    current = int(time.time() // TOTP_STEP)
    for offset in range(-window, window + 1):
        step = current + offset
        if hmac.compare_digest(totp_code(secret, step * TOTP_STEP), code):
            if last_step is not None and step <= int(last_step):
                return False, None
            return True, step
    return False, None


def provisioning_uri(email: str, secret: str, issuer: str = "FraudGuard AI") -> str:
    label = quote(f"{issuer}:{email}")
    return (
        f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer)}"
        f"&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_STEP}"
    )


def format_secret(secret: str) -> str:
    return " ".join(secret[i:i + 4] for i in range(0, len(secret), 4))


# ---------------------------------------------------------------------------
# Jetons de session
# ---------------------------------------------------------------------------
def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
