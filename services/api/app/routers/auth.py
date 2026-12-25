"""SS-03: login, the current user, password change, optional self sign-up."""
import os

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import auth, models
from app.db import get_db
from app.limits import limit_login, usage
from app.schemas.auth import LoginRequest, PasswordChange, SignupRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])

# Self sign-up gives the "user" role only; off unless explicitly enabled.
ALLOW_SIGNUP = os.environ.get("ALLOW_SIGNUP", "false").lower() == "true"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _token(user: models.User) -> TokenOut:
    token, expires = auth.issue_token(user)
    return TokenOut(access_token=token, expires_in=expires, user=UserOut.model_validate(user))


@router.post("/login", response_model=TokenOut, dependencies=[Depends(limit_login)])
def login(body: LoginRequest, db: Session = Depends(get_db)):
    """Log in with e-mail and password; send the returned ``access_token`` in the ``Authorization: Bearer`` header."""
    return _token(auth.authenticate(db, body.email, body.password))


@router.get("/me", response_model=UserOut)
def me(user: models.User = Depends(auth.current_user)):
    return user


@router.get("/quota")
def quota(user: models.User = Depends(auth.current_user), db: Session = Depends(get_db)):
    """Quota usage (KD-14): queued/running jobs and jobs started in the last 24 hours.
    ``limit: null`` means no limit (an admin, or the limit is turned off)."""
    u = usage(db, user)
    return {k: v for k, v in u.items() if not k.startswith("_")}


@router.post("/password", response_model=TokenOut)
def change_password(body: PasswordChange, user: models.User = Depends(auth.current_user),
                    db: Session = Depends(get_db)):
    """Changing the password revokes every old token; a new token is returned."""
    if not auth.verify_password(user.password_hash, body.current_password):
        raise _error(403, "WRONG_PASSWORD", "Current password is wrong")
    if problem := auth.password_problem(body.new_password):
        raise _error(422, "WEAK_PASSWORD", problem)
    user.password_hash = auth.hash_password(body.new_password)
    user.token_version += 1
    db.commit()
    return _token(user)


@router.post("/signup", response_model=TokenOut, status_code=201, dependencies=[Depends(limit_login)])
def signup(body: SignupRequest, db: Session = Depends(get_db)):
    if not ALLOW_SIGNUP:
        raise _error(403, "SIGNUP_DISABLED", "Accounts are created by an administrator")
    return _token(create_user(db, body.email, body.password, "user"))


def create_user(db: Session, email: str, password: str, role: str) -> models.User:
    if problem := auth.password_problem(password):
        raise _error(422, "WEAK_PASSWORD", problem)
    user = models.User(email=auth.normalise_email(email), password_hash=auth.hash_password(password),
                       role=role, is_active=True, token_version=0, failed_logins=0)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise _error(409, "EMAIL_TAKEN", "An account with this e-mail exists")
    db.refresh(user)
    return user
