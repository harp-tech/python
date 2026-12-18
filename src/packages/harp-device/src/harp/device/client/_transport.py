"""Byte transport abstraction for Harp devices."""

from typing import Protocol, runtime_checkable


class TransportError(Exception):
    """Raised by a transport when the underlying byte channel fails."""


@runtime_checkable
class ITransport(Protocol):
    """Byte channel a :class:`~harp.device.client.Device` drives.

    Owns no protocol logic. Failures are reported as :class:`TransportError`.
    """

    def open(self) -> None: ...

    def write(self, data: bytes) -> None: ...

    def read(self) -> bytes:
        """Return available bytes, or ``b''`` on idle/timeout."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class IAsyncTransport(Protocol):
    """Byte channel an :class:`~harp.device.client.AsyncDevice` drives, without blocking
    the event loop.

    Owns no protocol logic. Failures are reported as :class:`TransportError`.
    """

    async def open(self) -> None: ...

    async def write(self, data: bytes) -> None: ...

    async def read(self) -> bytes:
        """Wait until bytes are available, and return them.

        Unlike :meth:`ITransport.read`, this must not return ``b''`` when idle but wait
        instead, since a read that never suspends starves the event loop. ``b''`` is
        allowed only once :meth:`close` is called, which must make a pending read
        return or raise promptly.
        """
        ...

    async def close(self) -> None: ...
