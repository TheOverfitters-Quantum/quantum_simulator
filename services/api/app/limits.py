"""Job quotas and request rate limits (KD-14).

Two different tools for two different problems:

* **Job quotas** protect the workers. They are counted in the database (the jobs table
  is the truth), per user: jobs waiting or running at once, and jobs started in the
  last 24 hours. A comparison counts as one job per device. Administrators are exempt.
  The check and the insert are not one transaction, so two requests arriving at the
  same moment can overshoot a limit by a few jobs; that is acceptable for a quota.
* **Rate limits** protect the API process and the login. They are fixed-window counters
  in Redis (shared by every API replica): per user for the endpoints that do work in the
  request (circuit validation transpiles, starting jobs and comparisons), per client
  address for login and sign-up. If Redis is unavailable the limits are skipped and
  logged, not enforced: the quota and the account lockout still hold.

Limits come from the environment; 0 turns one off.
"""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import timedelta, timezone
from typing import Callable, Optional

from fastapi import Depends, HTTPException, Request
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import models
from app.auth import current_user, has_role
from app.jobs import JobQueue, get_queue, now

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


MAX_ACTIVE_JOBS = _env_int("QUOTA_MAX_ACTIVE_JOBS", 20)
MAX_JOBS_PER_DAY = _env_int("QUOTA_MAX_JOBS_PER_DAY", 300)
WORK_REQUESTS_PER_MINUTE = _env_int("RATE_LIMIT_WORK_PER_MINUTE", 60)
LOGINS_PER_ADDRESS = _env_int("RATE_LIMIT_LOGIN_PER_5_MINUTES", 30)
DAY = timedelta(hours=24)
ACTIVE = ("queued", "running")


def _too_many(code: str, message: str, retry_after: Optional[int] = None, **extra) -> HTTPException:
    headers = {"Retry-After": str(max(1, retry_after))} if retry_after is not None else None
    return HTTPException(status_code=429, detail={"code": code, "message": message, **extra}, headers=headers)


# --- job quotas ------------------------------------------------------------------


def usage(db: Session, user: models.User) -> dict:
    jobs = models.SimulationJob
    active = db.query(func.count(jobs.id)).filter(jobs.owner_id == user.id, jobs.status.in_(ACTIVE)).scalar()
    since = now() - DAY
    started = db.query(jobs.created_at).filter(jobs.owner_id == user.id, jobs.created_at > since)
    day_count = started.count()
    oldest = started.order_by(jobs.created_at).first()
    exempt = has_role(user, "admin")
    return {
        "exempt": exempt,
        "active_jobs": {"used": active, "limit": None if exempt or not MAX_ACTIVE_JOBS else MAX_ACTIVE_JOBS},
        "jobs_last_24h": {"used": day_count, "limit": None if exempt or not MAX_JOBS_PER_DAY else MAX_JOBS_PER_DAY},
        "_oldest_in_day": oldest[0] if oldest else None,
    }


def check_job_quota(db: Session, user: models.User, new_jobs: int) -> None:
    """Raise 429 if starting ``new_jobs`` more jobs would exceed the user's quota."""
    u = usage(db, user)
    if u["exempt"]:
        return
    active, day = u["active_jobs"], u["jobs_last_24h"]
    if active["limit"] is not None and active["used"] + new_jobs > active["limit"]:
        raise _too_many(
            "QUOTA_ACTIVE_JOBS",
            f"At most {active['limit']} jobs may wait or run at once; you have {active['used']} "
            f"and asked for {new_jobs} more. Try again when some have finished.",
            retry_after=30, limit=active["limit"], used=active["used"], requested=new_jobs,
        )
    if day["limit"] is not None and day["used"] + new_jobs > day["limit"]:
        oldest = u["_oldest_in_day"]
        if oldest is not None and oldest.tzinfo is None:  # SQLite
            oldest = oldest.replace(tzinfo=timezone.utc)
        retry = math.ceil(((oldest + DAY) - now()).total_seconds()) if oldest else 3600
        raise _too_many(
            "QUOTA_DAILY_JOBS",
            f"At most {day['limit']} jobs may be started in 24 hours; you have started {day['used']} "
            f"and asked for {new_jobs} more.",
            retry_after=retry, limit=day["limit"], used=day["used"], requested=new_jobs,
        )


# --- rate limits ------------------------------------------------------------------


class RateLimiter:
    """Fixed-window counter in Redis: ``hit`` returns seconds to wait, or None if allowed."""

    def __init__(self, client, prefix: str = "ratelimit"):
        self.client = client
        self.prefix = prefix

    def hit(self, key: str, limit: int, window_s: int) -> Optional[int]:
        if limit <= 0:
            return None
        window = int(time.time()) // window_s
        name = f"{self.prefix}:{key}:{window}"
        try:
            pipe = self.client.pipeline()
            pipe.incr(name)
            pipe.expire(name, window_s + 1)
            count = pipe.execute()[0]
        except Exception:  # noqa: BLE001 — Redis down: skip the limit rather than the request
            logger.warning("rate limiter unavailable; %s not limited", key)
            return None
        if count > limit:
            return (window + 1) * window_s - int(time.time())
        return None


def get_limiter(queue: JobQueue = Depends(get_queue)) -> RateLimiter:
    return RateLimiter(queue.client)


def client_address(request: Request) -> str:
    # Behind the proxy this is the real address only if uvicorn runs with
    # --proxy-headers --forwarded-allow-ips=<proxy> (see infra and KD-14).
    return request.client.host if request.client else "unknown"


def limit_work(scope: str = "work") -> Callable[..., models.User]:
    """Dependency for endpoints that do real work in the request: per-user limit."""

    def dependency(user: models.User = Depends(current_user),
                   limiter: RateLimiter = Depends(get_limiter)) -> models.User:
        if has_role(user, "admin"):
            return user
        wait = limiter.hit(f"{scope}:user:{user.id}", WORK_REQUESTS_PER_MINUTE, 60)
        if wait is not None:
            raise _too_many("RATE_LIMITED", f"At most {WORK_REQUESTS_PER_MINUTE} such requests per minute",
                            retry_after=wait)
        return user

    return dependency


def limit_login(request: Request, limiter: RateLimiter = Depends(get_limiter)) -> None:
    wait = limiter.hit(f"login:addr:{client_address(request)}", LOGINS_PER_ADDRESS, 300)
    if wait is not None:
        raise _too_many("RATE_LIMITED", "Too many login attempts from this address", retry_after=wait)
