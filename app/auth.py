"""Sign-up and login. Passwords are never stored as plain text: we store a salted PBKDF2 hash."""
import hashlib
import hmac
import os
import re
from datetime import datetime, timezone

from sqlalchemy import insert, select

from db import get_engine, users

ITERATIONS = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), ITERATIONS)
    return hmac.compare_digest(digest.hex(), digest_hex)


def sign_up(username: str, email: str, password: str):
    """Returns an error message, or None if it worked."""
    username, email = username.strip(), email.strip().lower()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,50}", username):
        return "Username must be 3-50 characters: letters, numbers, _ . -"
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return "Please enter a valid email address."
    if len(password) < 8:
        return "Password must be at least 8 characters."
    eng = get_engine()
    with eng.begin() as conn:
        taken = conn.execute(select(users.c.USERNAME).where(users.c.USERNAME == username)).first()
        if taken:
            return "That username is already taken."
        conn.execute(insert(users).values(
            USERNAME=username, EMAIL=email, PASSWORD_HASH=hash_password(password),
            CREATED_AT=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return None


def log_in(username: str, password: str):
    """Returns the user's email if the login is correct, otherwise None."""
    with get_engine().connect() as conn:
        row = conn.execute(select(users.c.EMAIL, users.c.PASSWORD_HASH)
                           .where(users.c.USERNAME == username.strip())).first()
    if row and check_password(password, row.PASSWORD_HASH):
        return row.EMAIL
    return None
