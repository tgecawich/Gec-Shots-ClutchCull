"""One kind of heavy work at a time on a small server.

Culling and number reading each fit in the server's 512MB on their own, but
not at the same moment (measured: a cull peaks at 396MB and the number reader
needs about 100MB more). They are separate tabs for one person, but the server
is shared, so one person can be culling while another sorts albums.

This gate keeps them apart. Cull requests overlap each other exactly as they
always have. A number read waits until no cull is running, and a cull waits
while a read is running. When both are queued they take turns, so a long cull
cannot shut a read out and a long album job cannot shut a cull out.

Culling is the product, so it never waits forever: a cull that has waited
`cull_wait` seconds goes ahead anyway. A read does the opposite: after
`read_wait` seconds it gives up with Busy, and the browser tries again.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class Busy(Exception):
    """A number read waited its whole allowance and culls were still running."""


class Gate:
    def __init__(self, cull_wait: float = 40.0, read_wait: float = 60.0):
        self.cull_wait = cull_wait
        self.read_wait = read_wait
        self._cond = threading.Condition()
        self._culls = 0            # cull requests running now
        self._reading = False      # a number read is running now
        self._culls_waiting = 0
        self._reads_waiting = 0
        # Who goes first when both kinds are waiting. A finished read hands the
        # turn to culls; a finished cull hands it back.
        self._turn = "read"

    @property
    def reading(self) -> bool:
        return self._reading

    @contextmanager
    def cull(self):
        with self._cond:
            self._culls_waiting += 1
            try:
                deadline = time.monotonic() + self.cull_wait
                while self._reading or (self._reads_waiting and self._turn == "read"):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break      # waited long enough: culling goes ahead
                    self._cond.wait(left)
            finally:
                self._culls_waiting -= 1
            self._culls += 1
        try:
            yield
        finally:
            with self._cond:
                self._culls -= 1
                self._turn = "read"
                self._cond.notify_all()

    @contextmanager
    def read(self):
        with self._cond:
            self._reads_waiting += 1
            try:
                deadline = time.monotonic() + self.read_wait
                while self._reading or self._culls or (self._culls_waiting and self._turn == "cull"):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise Busy()
                    self._cond.wait(left)
                self._reading = True
            finally:
                self._reads_waiting -= 1
                self._cond.notify_all()   # a cull held back for this read can go
        try:
            yield
        finally:
            with self._cond:
                self._reading = False
                self._turn = "cull"
                self._cond.notify_all()
