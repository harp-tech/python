"""Per-subscriber message buffers of the asynchronous device client."""

from collections import deque
from collections.abc import Callable
from typing import Any, Generic, Self, TypeVar

import asyncio
import logging

from harp.protocol import MessageType
from harp.protocol._register import RegisterBase

T = TypeVar("T")

_logger = logging.getLogger(__name__)


class MessageStream(Generic[T]):
    """An asynchronous iterator over the messages a device sends, for one subscriber.

    Returned by :meth:`AsyncDevice.events` and :meth:`AsyncDevice.messages`. Like a
    Bonsai subscription to a device, every stream receives every matching message,
    independently of other streams, from the moment it is created::

        async for msg in device.events(behavior.AnalogData):
            print(msg.payload)

    Messages are buffered until consumed. By default the buffer grows without bound.
    With ``max_buffer_bytes`` set, the oldest messages are dropped once the buffered
    frames exceed that many bytes (the newest message is always kept), and each drop
    is counted in :attr:`dropped`. A warning is logged on the first drop.

    The stream stops when it is closed, explicitly with :meth:`aclose` or by leaving
    an ``async with`` block, or when the device closes. If the transport fails, the
    buffered messages are delivered first, and the next wait then raises the
    :class:`~harp.device.client.TransportError`. A stream no longer referenced, such
    as one left by ``break`` from an ``async for`` over ``device.events(...)``, stops
    receiving messages; use ``async with`` to stop it deterministically.
    """

    def __init__(
        self,
        on_close: "Callable[[MessageStream[Any]], None]",
        register: type[RegisterBase[Any]] | None,
        message_types: frozenset[MessageType],
        max_buffer_bytes: int | None,
    ) -> None:
        if max_buffer_bytes is not None and max_buffer_bytes <= 0:
            raise ValueError(f"max_buffer_bytes must be positive, but was {max_buffer_bytes}.")
        self._on_close = on_close
        self._register = register  # None => every register, undecoded
        self._message_types = message_types
        self.max_buffer_bytes = max_buffer_bytes
        """The largest size, in bytes, of the buffered frames, or ``None`` for no bound."""
        self.dropped = 0
        """The number of messages dropped because the buffer was full."""
        self._buffer: deque[tuple[T, int]] = deque()
        self._size = 0
        self._ready = asyncio.Event()
        self._closed = False
        self._error: Exception | None = None

    @property
    def closed(self) -> bool:
        """Whether the stream has stopped receiving messages."""
        return self._closed

    def _push(self, msg: T, size: int) -> None:
        """Buffer ``msg``, dropping the oldest messages past the bound. Never blocks."""
        if self._closed:
            return
        self._buffer.append((msg, size))
        self._size += size
        cap = self.max_buffer_bytes
        if cap is not None:
            while self._size > cap and len(self._buffer) > 1:
                _, dropped_size = self._buffer.popleft()
                self._size -= dropped_size
                if self.dropped == 0:
                    _logger.warning(
                        "A message stream exceeded %d buffered bytes and dropped its oldest "
                        "messages; consume it faster or raise max_buffer_bytes.",
                        cap,
                    )
                self.dropped += 1
        self._ready.set()

    def _end(self, error: Exception | None = None) -> None:
        """Stop receiving, ending iteration once the buffer drains (raising ``error``)."""
        if self._closed:
            return
        self._closed = True
        self._error = error
        self._ready.set()

    async def aclose(self) -> None:
        """Stop receiving messages and discard those buffered. Idempotent."""
        self._end()
        self._buffer.clear()
        self._size = 0
        self._on_close(self)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> T:
        while not self._buffer:
            if self._closed:
                if self._error is not None:
                    raise self._error
                raise StopAsyncIteration
            self._ready.clear()
            await self._ready.wait()
        msg, size = self._buffer.popleft()
        self._size -= size
        return msg

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()
