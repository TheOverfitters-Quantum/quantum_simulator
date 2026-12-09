"""SS-03 user management (admin only)."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import auth, models
from app.db import get_db
from app.routers.auth import create_user
from app.schemas.auth import UserCreate, UserOut, UserUpdate

router = APIRouter(prefix="/users", tags=["users"], dependencies=[Depends(auth.require_role("admin"))])


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@router.get("", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)):
    return db.query(models.User).order_by(models.User.created_at).all()


@router.post("", response_model=UserOut, status_code=201)
def add_user(body: UserCreate, db: Session = Depends(get_db)):
    return create_user(db, body.email, body.password, body.role)


@router.patch("/{user_id}", response_model=UserOut)
def update_user(user_id: str, body: UserUpdate, db: Session = Depends(get_db)):
    """Rol değiştirme, devre dışı bırakma, şifre sıfırlama. Son aktif admin kaldırılamaz.

    Devre dışı bırakma ve şifre sıfırlama kullanıcının bütün token'larını geçersiz kılar."""
    user = db.get(models.User, user_id)
    if user is None:
        raise _error(404, "USER_NOT_FOUND", f"No user {user_id}")
    removes_admin = user.role == "admin" and user.is_active and (
        (body.role is not None and body.role != "admin") or body.is_active is False)
    if removes_admin:
        admins = db.query(models.User).filter(models.User.role == "admin", models.User.is_active.is_(True)).count()
        if admins <= 1:
            raise _error(409, "LAST_ADMIN", "At least one active administrator must remain")
    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        if not body.is_active and user.is_active:
            user.token_version += 1
        user.is_active = body.is_active
    if body.password is not None:
        if problem := auth.password_problem(body.password):
            raise _error(422, "WEAK_PASSWORD", problem)
        user.password_hash = auth.hash_password(body.password)
        user.token_version += 1
        user.failed_logins, user.locked_until = 0, None
    db.commit()
    db.refresh(user)
    return user
