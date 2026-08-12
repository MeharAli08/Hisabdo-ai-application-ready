"""
rate_limiter.py
----------------
[Day 12] A minimal in-memory sliding-window rate limiter.

This is intentionally dependency-free and process-local, which is enough
for a POC / single-instance deployment. It is NOT sufficient for a
multi-instance production deployment (see note below) — it exists here to
demonstrate the pattern and give the API real protection today.

Production note: once the API runs behind a load balancer with multiple
instances, this must be replaced with a shared store (e.g. Redis) so
limits are enforced across instances, not per-process. This is called out
again in ARCHITECTURE.md / RESEARCH.md.
"""

import time
from collections import defaultdict, deque
from threading import Lock


class RateLimiter:
    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def is_allowed(self, key: str) -> tuple[bool, int]:
        """
        Returns (allowed, retry_after_seconds).
        `key` is typically the client IP (or user_id, if authenticated).
        """
        now = time.time()
        with self._lock:
            hits = self._hits[key]
            # drop hits outside the sliding window
            while hits and hits[0] <= now - self.window_seconds:
                hits.popleft()

            if len(hits) >= self.max_requests:
                retry_after = int(self.window_seconds - (now - hits[0])) + 1
                return False, retry_after

            hits.append(now)
            return True, 0


# Shared instance used by the API. 30 requests / 60s per client is a
# reasonable POC default for a form-fill / bulk-import use case; tune per
# real traffic patterns (see RESEARCH.md "Rate limits").
default_limiter = RateLimiter(max_requests=30, window_seconds=60)
bulk_limiter = RateLimiter(max_requests=5, window_seconds=60)  # bulk is heavier
