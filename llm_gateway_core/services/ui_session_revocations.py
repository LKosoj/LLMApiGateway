"""Server-side revocation of browser UI sessions.

Session cookies are stateless HMAC tokens, so logout alone cannot make a copy
of the cookie stop working. Two mechanisms close that gap:

* ``revoke`` stores ``sha256(nonce)`` of one session; every renewed copy of
  that cookie keeps the same nonce and is rejected too.
* ``bump_generation`` increments a global generation that is part of the
  signed cookie payload, which ends every session at once ("log out
  everywhere").

The gateway runs a single worker (single-worker lease), so the in-memory state
is authoritative for request checks; ``UiSessionsDB`` keeps it across restarts.
Mutations write the database first and update memory only after the write
succeeded, so a failed write never reports a revocation that did not persist.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..db.ui_sessions_db import UiSessionsDB

# Lives here rather than in middleware/auth.py so this service can size
# revocation records without importing the middleware (import cycle).
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60


def hash_session_nonce(nonce: str) -> str:
    return hashlib.sha256(nonce.encode("utf-8")).hexdigest()


class UiSessionRevocations:
    def __init__(
        self, db: UiSessionsDB, *, generation: int, revoked: dict[str, int]
    ) -> None:
        self._db = db
        self._generation = generation
        self._revoked = dict(revoked)
        self._lock = threading.Lock()

    @classmethod
    def load(cls, db: UiSessionsDB, *, now: int) -> UiSessionRevocations:
        generation, revoked = db.load_state(now=now)
        return cls(db, generation=generation, revoked=revoked)

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def is_revoked(self, nonce: str) -> bool:
        nonce_hash = hash_session_nonce(nonce)
        with self._lock:
            return nonce_hash in self._revoked

    # Database I/O runs outside the lock: the lock is also taken by request
    # checks on the event loop, which must never wait on a SQLite write.
    def revoke(self, nonce: str) -> None:
        # A copy of the cookie renewed before logout carries the same nonce
        # and expires no later than now + TTL, so the record must outlive it.
        nonce_hash = hash_session_nonce(nonce)
        expires_at = int(time.time()) + SESSION_TTL_SECONDS
        self._db.insert_revocation(nonce_hash, expires_at)
        with self._lock:
            self._revoked[nonce_hash] = max(
                expires_at, self._revoked.get(nonce_hash, expires_at)
            )

    def bump_generation(self) -> int:
        generation = self._db.increment_generation()
        with self._lock:
            self._generation = max(self._generation, generation)
            return self._generation

    def purge_expired(self, *, now: int) -> int:
        deleted = self._db.delete_expired_revocations(now=now)
        with self._lock:
            self._revoked = {
                nonce_hash: expires_at
                for nonce_hash, expires_at in self._revoked.items()
                if expires_at > now
            }
        return deleted
