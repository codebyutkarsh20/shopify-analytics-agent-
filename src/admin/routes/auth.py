"""Authentication routes: login, logout, password change."""

import time
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from src.admin.auth import create_access_token, verify_password, hash_password
from src.admin.dependencies import get_current_admin
from src.admin.schemas import LoginRequest, LoginResponse, ChangePasswordRequest
from src.utils.logger import get_logger

router = APIRouter(prefix="/api/auth", tags=["auth"])
logger = get_logger(__name__)

# Will be set by app.py at startup
_queries = None

# Login brute-force throttle (Item 5). In-memory sliding window keyed by IP.
# Not persistent across restarts — acceptable because a restart resets the
# window and this is about defeating automated hammering, not rate-shaping.
_LOGIN_WINDOW_SECONDS = 300   # 5 min
_LOGIN_MAX_ATTEMPTS = 5
_login_attempts: "defaultdict[str, list[float]]" = defaultdict(list)


def _check_login_throttle(client_ip: str) -> None:
    """Raise 429 if this IP has exceeded the login attempt budget.

    A "login attempt" is counted on EVERY call (success or failure). A
    successful login is cheap, an attacker's failures chew through the
    budget. 5 attempts per 5 minutes is ample for a human.
    """
    now = time.monotonic()
    window_start = now - _LOGIN_WINDOW_SECONDS
    attempts = _login_attempts[client_ip]
    # Prune expired timestamps.
    attempts[:] = [t for t in attempts if t >= window_start]
    if len(attempts) >= _LOGIN_MAX_ATTEMPTS:
        retry_after = int(attempts[0] + _LOGIN_WINDOW_SECONDS - now) + 1
        logger.warning(
            "Login throttled",
            client_ip=client_ip,
            attempts_in_window=len(attempts),
            retry_after=retry_after,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many login attempts. Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
    attempts.append(now)


def set_queries(queries):
    global _queries
    _queries = queries


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest, request: Request, response: Response):
    client_ip = request.client.host if request.client else "unknown"
    _check_login_throttle(client_ip)

    admin = _queries.get_admin_by_username(body.username)
    if not admin or not verify_password(body.password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    if not admin.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account disabled")

    token = create_access_token(admin.username)
    _queries.update_admin_last_login(admin.username)

    # Set httpOnly cookie
    response.set_cookie(
        key="admin_token",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,  # 24 hours
        path="/",
    )

    return LoginResponse(
        message="Login successful",
        must_change_password=admin.must_change_password,
    )


@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(key="admin_token", path="/")
    return {"message": "Logged out"}


@router.get("/me")
async def get_me(username: str = Depends(get_current_admin)):
    must_change = _queries.admin_must_change_password(username)
    return {"username": username, "must_change_password": must_change}


@router.post("/change-password")
async def change_password(
    body: ChangePasswordRequest,
    response: Response,
    username: str = Depends(get_current_admin),
):
    admin = _queries.get_admin_by_username(username)
    if not admin or not verify_password(body.current_password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Current password is incorrect")

    if len(body.new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")

    new_hash = hash_password(body.new_password)
    _queries.update_admin_password(username, new_hash)

    # Re-issue token
    token = create_access_token(username)
    response.set_cookie(
        key="admin_token",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,
        path="/",
    )

    return {"message": "Password changed successfully"}
