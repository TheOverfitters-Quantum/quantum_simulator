"""Authentication and role checks (SS-03).

* Passwords: argon2id (argon2-cffi), at least ``MIN_PASSWORD_LENGTH`` characters.
* Tokens: short-lived JWT (HS256, ``API_SECRET_KEY``) carrying the user id and the
  user's ``token_version``. Every request re-reads the user, so deactivation, a role
  change or a password change takes effect at once; bumping ``token_version`` revokes
  every token already issued.
* Brute force: ``MAX_FAILED_LOGINS`` wrong passwords lock the account for
  ``LOCKOUT_MINUTES``. Unknown e-mails cost the same hashing time as known ones.
* Roles: ``user`` < ``model_manager`` < ``admin``; ``require_role`` lets a role and
  every role above it through.

Outside ``API_ENV=development`` the API refuses to start with a missing, default or
short secret (``check_settings``, called at startup).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app import models
from app.db import get_db

logger = logging.getLogger(__name__)

API_ENV = os.environ.get("API_ENV", "development")
SECRET_KEY = os.environ.get("API_SECRET_KEY", "change-me")
ALGORITHM = "HS256"
ISSUER = "kuantum-simulator-platformu"
ACCESS_TOKEN_MINUTES = int(os.environ.get("ACCESS_TOKEN_MINUTES", "60"))
MIN_PASSWORD_LENGTH = 10
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15
ROLE_RANK = {role: rank for rank, role in enumerate(models.USER_ROLES)}

_hasher = PasswordHasher()
_DUMMY_HASH = _hasher.hash("timing-equaliser-not-a-password")
_bearer = HTTPBearer(auto_error=False, description="POST /auth/login ile alınan access token")


class SettingsError(RuntimeError):
    pass


def check_settings() -> None:
    weak = len(SECRET_KEY) < 32 or SECRET_KEY in {"change-me", "secret", "changeme"}
    if weak and API_ENV != "development":
        raise SettingsError("API_SECRET_KEY must be set to a random value of at least 32 characters.")
    if weak:
        logger.warning("API_SECRET_KEY is weak; acceptable only for local development.")


def now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: Optional[datetime]) -> Optional[datetime]:
    # SQLite returns naive datetimes; everything here is UTC.
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


# --- passwords -----------------------------------------------------------------


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def password_problem(password: str) -> Optional[str]:
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must have at least {MIN_PASSWORD_LENGTH} characters."
    if password.strip() != password or not password.strip():
        return "Password must not start or end with spaces."
    return None


def normalise_email(email: str) -> str:
    return email.strip().lower()


# --- tokens --------------------------------------------------------------------


def issue_token(user: models.User) -> tuple[str, int]:
    issued = now()
    claims = {
        "sub": user.id, "ver": user.token_version, "iss": ISSUER,
        "iat": issued, "exp": issued + timedelta(minutes=ACCESS_TOKEN_MINUTES),
    }
    return jwt.encode(claims, SECRET_KEY, algorithm=ALGORITHM), ACCESS_TOKEN_MINUTES * 60


def _unauthorised(message: str = "Not authenticated") -> HTTPException:
    return HTTPException(status_code=401, detail={"code": "UNAUTHENTICATED", "message": message},
                         headers={"WWW-Authenticate": "Bearer"})


def authenticate(db: Session, email: str, password: str) -> models.User:
    """Check a login; updates the failure counter and lockout. Raises 401/423."""
    user = db.query(models.User).filter(models.User.email == normalise_email(email)).first()
    if user is None:
        verify_password(_DUMMY_HASH, password)  # same cost as a real check
        raise _unauthorised("Wrong e-mail or password")
    locked_until = _aware(user.locked_until)
    if locked_until and locked_until > now():
        raise HTTPException(status_code=423, detail={
            "code": "ACCOUNT_LOCKED", "message": f"Too many failed logins; try again after {locked_until.isoformat()}"})
    if not verify_password(user.password_hash, password):
        user.failed_logins += 1
        if user.failed_logins >= MAX_FAILED_LOGINS:
            user.locked_until, user.failed_logins = now() + timedelta(minutes=LOCKOUT_MINUTES), 0
            logger.warning("account %s locked after repeated failed logins", user.id)
        db.commit()
        raise _unauthorised("Wrong e-mail or password")
    if not user.is_active:
        raise _unauthorised("Account is deactivated")
    user.failed_logins, user.locked_until, user.last_login_at = 0, None, now()
    if _hasher.check_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
    db.commit()
    return user


# --- dependencies ----------------------------------------------------------------


def current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    db: Session = Depends(get_db),
) -> models.User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorised()
    try:
        claims = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM], issuer=ISSUER,
                            options={"require": ["sub", "ver", "exp", "iat", "iss"]})
    except jwt.ExpiredSignatureError:
        raise _unauthorised("Token expired")
    except jwt.InvalidTokenError:
        raise _unauthorised("Invalid token")
    user = db.get(models.User, claims["sub"])
    if user is None or not user.is_active or claims["ver"] != user.token_version:
        raise _unauthorised("Token is no longer valid")
    return user


def has_role(user: models.User, role: str) -> bool:
    return ROLE_RANK.get(user.role, -1) >= ROLE_RANK[role]


def require_role(role: str) -> Callable[..., models.User]:
    def dependency(user: models.User = Depends(current_user)) -> models.User:
        if not has_role(user, role):
            raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": f"Requires role {role}"})
        return user

    return dependency


def can_see(user: models.User, owner_id: Optional[str]) -> bool:
    """Owners see their own rows; admins see everything (rows from before SS-03 have no owner)."""
    return has_role(user, "admin") or (owner_id is not None and owner_id == user.id)
