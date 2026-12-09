"""Operator commands. The first administrator is created here, since the API itself
only lets administrators create accounts:

    python -m app.manage create-user --email admin@example.org --role admin

The password is read from the NEW_USER_PASSWORD environment variable, or asked for.
"""
import argparse
import getpass
import os
import sys

from app import auth, models
from app.db import get_db


def create_user(email: str, role: str, password: str) -> models.User:
    if problem := auth.password_problem(password):
        sys.exit(problem)
    db = next(get_db())
    try:
        if db.query(models.User).filter(models.User.email == auth.normalise_email(email)).first():
            sys.exit(f"{email} already exists")
        user = models.User(email=auth.normalise_email(email), password_hash=auth.hash_password(password),
                           role=role, is_active=True, token_version=0, failed_logins=0)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    finally:
        db.close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Kuantum Simülatör Platformu — yönetim komutları")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-user", help="kullanıcı oluştur (ilk admin dahil)")
    c.add_argument("--email", required=True)
    c.add_argument("--role", choices=models.USER_ROLES, default="user")
    a = p.parse_args(argv)
    password = os.environ.get("NEW_USER_PASSWORD") or getpass.getpass("Şifre: ")
    user = create_user(a.email, a.role, password)
    print(f"{user.email} ({user.role}) oluşturuldu: {user.id}")


if __name__ == "__main__":
    main()
