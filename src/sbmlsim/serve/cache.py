"""The cache of the answers of the simulations, by the hash of their request.

A response of the service is addressed by its `spec_hash`, the hash of the
resolved request (`sbmlsim.serve.app`), which covers everything which changes
its numbers: the model, the declaration of the panel, the settings of the
simulator and the values of the knobs. A body of that hash is therefore the
one answer of that request forever, which is what a `ResponseCache` keeps: a
presentation of many viewers who turn the same knob to the same value costs
one simulation, and the stored body is served as it is, its provenance
included, so a reader who asks twice is told of the one run which computed it.

The cache is the one of an application (`sbmlsim.serve.app.create_app`) and
never a global of the module, so two applications in one process never serve
each other's bodies.

A service runs its sync routes in a thread pool, so two requests are genuinely
concurrent: every operation which reads or writes the entries holds the lock
of the cache (`get`, `put`, `len`), and none of them holds it over anything
slow, a simulation least of all - a run happens between the `get` which missed
and the `put` which stores its answer. Two concurrent requests of one hash may
therefore both simulate and both store the same body, which costs a second run
and never a wrong answer.

`BoundedCache` is the bounded mapping both caches of the service are: the
responses here and the runs which the panels of one simulation share
(`sbmlsim.serve.runner.PanelRunner`), each of its own bound. The bound is one
of bytes and not of entries, since the entries differ by orders of magnitude:
the answer of one point of a panel of one curve is kilobytes, the one of a grid
at the limits of a declaration tens of megabytes. The entry which was used
least recently is evicted until the entries fit, and an entry larger than the
whole bound is not kept at all, so its request is served and simulated again
the next time.

A cache keeps the encoded body of a response and not the response: the body is
what the route answers with, so a hit is a `Response` of those bytes and
nothing is serialized on the event loop of the server, which a cache of the
response model cost about 0.28 s of a blocked loop per hit at the declared
limits (#521). The body of a miss is encoded in the thread of the request and
inside the bound of the runner, so the encoding of an answer is part of the
work the admission of a model bounds.

The bytes of an entry are therefore the bytes of its body, measured and not
estimated. A number of a body is about 20 bytes of JSON, so the four curves of
the glimepiride page of pkdb_models over its largest grid, 64 points of 501
times, are about 2.6 MB and an answer at the limits a declaration may state
(`sbmlsim.panel.MAX_CURVES` curves over `MAX_GRID` points of `MAX_POINTS + 1`
times) about 41 MB. A cache of `MAX_BYTES` (256 MiB) thus keeps about a
hundred such answers of the glimepiride page or six at the limits, and
thousands of the answers of one point.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from sbmlsim.serve.payload import (
        LiveSimulateResponse,
        PopulationResponse,
        SimulateResponse,
    )

logger = logging.getLogger(__name__)

__all__ = ["MAX_BYTES", "BoundedCache", "ResponseCache", "encode_response"]

#: the bytes of the responses a cache keeps by default, 256 MiB, see the module
MAX_BYTES: Final = 256 * 2**20


class BoundedCache[V]:
    """A mapping of at most a number of bytes of entries by their key, see the module.

    The entry which was used least recently is the one which is evicted when
    the entries are more bytes than the bound, and a `get` of an entry is a
    use of it; an entry of more bytes than the bound is not kept. Every
    operation holds the lock of the cache and none of them holds it over
    anything slow, so the cache is safe under the thread pool of a server.
    """

    def __init__(
        self, max_bytes: int, size: Callable[[V], int], what: str = "entry"
    ) -> None:
        """Create an empty cache of at most a number of bytes.

        Args:
            max_bytes: the bytes the entries of the cache hold at most; the
                ones which were used least recently are evicted when an entry
                is stored above it.
            size: the bytes of an entry, computed once when it is stored.
            what: what an entry is, e.g. `response`, which the refusal of a
                bound and the log of an eviction name.

        Raises:
            ValueError: for a cache of fewer than one byte.
        """
        if max_bytes < 1:
            raise ValueError(
                f"A cache of {what}s keeps at least one byte, not {max_bytes}."
            )
        self._max_bytes = max_bytes
        self._size = size
        self._what = what
        #: the entries by their key, the least recently used one first
        self._entries: OrderedDict[str, V] = OrderedDict()
        #: the bytes of every entry by its key
        self._sizes: dict[str, int] = {}
        #: the bytes of all entries
        self._bytes = 0
        #: the lock of every read and write of the entries, see the module
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        """Get the representation, which carries no entry."""
        return f"{type(self).__name__}(max_bytes={self._max_bytes})"

    def __len__(self) -> int:
        """Get the number of entries the cache holds."""
        with self._lock:
            return len(self._entries)

    @property
    def max_bytes(self) -> int:
        """The bytes the entries of the cache hold at most, see `__init__`."""
        return self._max_bytes

    @property
    def nbytes(self) -> int:
        """The bytes the entries of the cache hold now."""
        with self._lock:
            return self._bytes

    def get(self, key: str) -> V | None:
        """Get the entry which is stored under a key, and use it.

        Args:
            key: the key of the entry.

        Returns:
            The entry as it was stored, or `None` for a key the cache does not
            hold.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry

    def store(self, key: str, entry: V) -> bool:
        """Store an entry under a key as the most recently used one.

        A key which is stored already is replaced by the given entry and stays
        one entry. An entry of more bytes than the bound of the cache is not
        kept, and an entry it would replace is removed, so the cache never
        answers a key with an entry older than the last one stored.

        Args:
            key: the key of the entry.
            entry: the entry.

        Returns:
            Whether the entry is kept.
        """
        size = self._size(entry)
        evicted: list[str] = []
        with self._lock:
            self._remove(key)
            kept = size <= self._max_bytes
            if kept:
                self._entries[key] = entry
                self._sizes[key] = size
                self._bytes += size
                while self._bytes > self._max_bytes:
                    oldest = next(iter(self._entries))
                    self._remove(oldest)
                    evicted.append(oldest)
        if not kept:
            logger.debug(
                "The %s '%s' of %d bytes is larger than the cache of %d bytes and "
                "is not kept.",
                self._what,
                key,
                size,
                self._max_bytes,
            )
        for one in evicted:
            logger.debug("The %s '%s' was evicted from the cache.", self._what, one)
        return kept

    def _remove(self, key: str) -> None:
        """Remove the entry of a key, if there is one; the caller holds the lock."""
        if self._entries.pop(key, None) is not None:
            self._bytes -= self._sizes.pop(key)


def encode_response(
    response: SimulateResponse | LiveSimulateResponse | PopulationResponse,
) -> bytes:
    """Get the JSON body of a response, what a route answers with.

    The one encoding of an answer of the service, which the routes and the
    cache share, so a body which was stored is the body which was answered.
    It is called in the thread of a request and never on the event loop, see
    the module.

    Args:
        response: the response of a panel, of a map panel, of a live figure
            or of a population panel.

    Returns:
        The body, the JSON of the response encoded as UTF-8.
    """
    return response.model_dump_json().encode("utf-8")


class ResponseCache(BoundedCache[bytes]):
    """The bodies of the answers of the simulations by their hash, see the module.

    The body which was used least recently is the one which is evicted when
    the bodies are more bytes than the bound, and a `get` of an entry is a use
    of it, so the knobs a presentation turns to again and again stay in it.
    """

    def __init__(self, max_bytes: int = MAX_BYTES) -> None:
        """Create an empty cache of at most a number of bytes of bodies.

        Args:
            max_bytes: the bytes the bodies of the cache hold at most, see
                the module.

        Raises:
            ValueError: for a cache of fewer than one byte.
        """
        super().__init__(max_bytes, len, what="response")

    def put(self, spec_hash: str, body: bytes) -> bool:
        """Store the body of a response as the most recently used entry.

        A hash which is stored already is replaced by the given body, which is
        the same body of the same request, and stays one entry; a body of more
        bytes than the cache is not kept.

        Args:
            spec_hash: the `spec_hash` of the response, its key.
            body: the body, see `encode_response`.

        Returns:
            Whether the body is kept.
        """
        return self.store(spec_hash, body)
