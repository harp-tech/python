"""Transport-agnostic asynchronous Harp device."""

from collections.abc import Generator
from types import EllipsisType
from typing import Any, ClassVar, Generic, Self, TypeVar, overload

import asyncio
import logging
import weakref

from harp.protocol import HarpMessage, MessageType
from harp.protocol._register import RegisterBase

from harp.device.core import WhoAmI
from harp.device.schema import DeviceModuleLike

from ._common import (
    DeviceError,
    MessageTypeFilter,
    check_who_am_i,
    expected_who_am_i,
    normalize_message_types,
)
from ._framer import HarpFramer
from ._stream import MessageStream
from ._transport import IAsyncTransport, TransportError

M = TypeVar("M", bound="DeviceModuleLike | None")
P = TypeVar("P")

_logger = logging.getLogger(__name__)

_IDLE_DELAY = 0.001
"""Seconds the reader waits before reading again after a transport returned no bytes."""


class AsyncDevice(Generic[M]):
    """Harp device protocol logic over an :class:`~harp.device.client.IAsyncTransport`,
    for use from :mod:`asyncio` without blocking the event loop.

    The asynchronous counterpart of :class:`~harp.device.client.Device`: :meth:`read`
    and :meth:`write` take a register class and are awaited, and messages the device
    sends are consumed as streams with :meth:`events` and :meth:`messages`. Open it
    with ``async with``, or by awaiting it (or :meth:`open`) and closing it with
    :meth:`close`::

        async with AsyncDevice(transport, behavior) as dev:
            who_am_i = await dev.read(core.WhoAmI)

        dev = await AsyncDevice(transport, behavior)
        try:
            await dev.write(behavior.OperationControl, payload)
        finally:
            await dev.close()

    Pass a ``device_module`` to validate device identity on open. ``raise_on_error``
    and the failures a request can raise behave as on
    :class:`~harp.device.client.Device`. Closing the device while a request waits for
    its reply raises :class:`~harp.device.client.TransportError` from that request. A
    request waits ``REPLY_TIMEOUT`` for its reply; to give up sooner, wrap it in
    :func:`asyncio.timeout`.

    Cancelling a request after its frame was sent leaves the reply unclaimed: it is
    not mistaken for the reply to a later request, and still reaches the streams that
    observe its message type.

    ``max_buffer_bytes`` is the default bound of every stream, as described on
    :class:`~harp.device.client.MessageStream`; ``None`` (the default) buffers without
    bound.
    """

    REPLY_TIMEOUT: ClassVar[float] = 5.0  # seconds

    @overload
    def __init__(
        self,
        transport: IAsyncTransport,
        device_module: M,
        *,
        raise_on_error: bool = ...,
        max_buffer_bytes: int | None = ...,
    ) -> None: ...

    @overload
    def __init__(
        self: "AsyncDevice[None]",
        transport: IAsyncTransport,
        device_module: None = ...,
        *,
        raise_on_error: bool = ...,
        max_buffer_bytes: int | None = ...,
    ) -> None: ...

    def __init__(
        self,
        transport: IAsyncTransport,
        device_module: M | None = None,
        *,
        raise_on_error: bool = True,
        max_buffer_bytes: int | None = None,
    ) -> None:
        if max_buffer_bytes is not None and max_buffer_bytes <= 0:
            raise ValueError(f"max_buffer_bytes must be positive, but was {max_buffer_bytes}.")
        self._transport = transport
        self._device_module = device_module
        self.raise_on_error = raise_on_error
        self.max_buffer_bytes = max_buffer_bytes
        """The default bound, in bytes, of the buffer of each new stream."""
        self._framer = HarpFramer()
        self._pending: dict[tuple[int, MessageType], list[asyncio.Future[HarpMessage]]] = {}
        # A frame is one transport write, and writes from concurrent requests must not
        # interleave on the wire, or neither frame reaches the device intact.
        self._write_lock = asyncio.Lock()
        self._fault: Exception | None = None
        self._is_open = False
        self._reader: asyncio.Task[None] | None = None
        # Weak, so a stream nobody references any more stops receiving messages.
        self._streams: weakref.WeakSet[MessageStream[Any]] = weakref.WeakSet()

    @property
    def module(self) -> M:
        """The device module injected at construction, or ``None`` if not set."""
        return self._device_module  # type: ignore[return-value]

    @property
    def is_open(self) -> bool:
        """Whether the device is open."""
        return self._is_open

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def open(self) -> Self:
        """Open the transport, start reading and validate identity. No-op if open."""
        if self._is_open:
            return self
        await self._transport.open()
        self._fault = None
        self._framer = HarpFramer()
        self._is_open = True
        self._reader = asyncio.create_task(self._read_loop(), name=f"{type(self).__name__}-reader")
        try:
            await self._validate_whoami()
        except BaseException:
            await self.close()
            raise
        return self

    async def _validate_whoami(self) -> None:
        if expected_who_am_i(self._device_module) is None:
            return
        actual = int((await self.read(WhoAmI)).payload)
        check_who_am_i(self._device_module, actual)  # type: ignore[arg-type]

    async def close(self) -> None:
        """Stop reading, fail pending requests, end every stream and close the
        transport. Idempotent."""
        if not self._is_open:
            return
        self._is_open = False
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
        self._fail(TransportError("The device was closed."), log=False)
        await self._transport.close()

    def __await__(self) -> Generator[Any, None, Self]:
        return self.open().__await__()

    async def __aenter__(self) -> Self:
        return await self.open()

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Register access
    # ------------------------------------------------------------------

    async def read(
        self,
        register: type[RegisterBase[P]],
        *,
        timestamp: float | None = None,
        port: int = 255,
    ) -> HarpMessage[P]:
        """Read ``register`` and return the reply of the device, decoded by it."""
        frame = register.format(message_type=MessageType.Read, timestamp=timestamp, port=port)
        msg = await self._request(register.address, MessageType.Read, frame)
        return msg.decode(register)

    async def write(
        self,
        register: type[RegisterBase[P]],
        value: Any,
        *,
        timestamp: float | None = None,
        port: int = 255,
    ) -> HarpMessage[P]:
        """Write ``value`` to ``register`` and return the reply of the device, decoded
        by it."""
        frame = register.format(
            value, message_type=MessageType.Write, timestamp=timestamp, port=port
        )
        msg = await self._request(register.address, MessageType.Write, frame)
        return msg.decode(register)

    # ------------------------------------------------------------------
    # Streams
    # ------------------------------------------------------------------

    def events(
        self,
        register: type[RegisterBase[P]],
        *,
        message_types: MessageTypeFilter = MessageType.Event,
        max_buffer_bytes: int | None | EllipsisType = ...,
    ) -> MessageStream[HarpMessage[P]]:
        """A stream of the messages the device sends for ``register``, each typed by
        its payload.

        By default only unsolicited ``Event`` messages are delivered. Pass
        ``message_types`` to also observe ``Read``/``Write`` replies. A message that
        fails to decode is logged and skipped.

        The stream receives messages from the moment it is created.
        ``max_buffer_bytes`` overrides the default bound of the device for this
        stream. See :class:`~harp.device.client.MessageStream`.
        """
        return self._add_stream(register, message_types, max_buffer_bytes)

    def messages(
        self,
        *,
        message_types: MessageTypeFilter = MessageType.Event,
        max_buffer_bytes: int | None | EllipsisType = ...,
    ) -> MessageStream[HarpMessage]:
        """A stream of the raw messages the device sends for every register, whose
        type is in ``message_types`` (default: ``Event`` only). See :meth:`events`."""
        return self._add_stream(None, message_types, max_buffer_bytes)

    def _add_stream(
        self,
        register: type[RegisterBase[Any]] | None,
        message_types: MessageTypeFilter,
        max_buffer_bytes: int | None | EllipsisType,
    ) -> MessageStream[Any]:
        if isinstance(max_buffer_bytes, EllipsisType):
            max_buffer_bytes = self.max_buffer_bytes
        stream: MessageStream[Any] = MessageStream(
            self._remove_stream, register, normalize_message_types(message_types), max_buffer_bytes
        )
        if self._fault is None:
            self._streams.add(stream)  # also before open, to catch the first messages
        elif self._is_open:
            stream._end(self._fault)  # the transport failed
        else:
            stream._end()  # the device was closed
        return stream

    def _remove_stream(self, stream: MessageStream[Any]) -> None:
        self._streams.discard(stream)

    def _publish(self, msg: HarpMessage) -> None:
        """Push ``msg`` to every matching stream, decoding it once per register."""
        size = len(msg.bytes)
        decoded: dict[Any, HarpMessage | None] = {}
        for stream in list(self._streams):
            if msg.message_type not in stream._message_types:
                continue
            register = stream._register
            if register is None:
                stream._push(msg, size)
                continue
            if register.address != msg.address:
                continue
            decoder = register
            if decoder not in decoded:
                try:
                    decoded[decoder] = msg.decode(decoder)
                except Exception:
                    _logger.exception(
                        "Failed to parse %r for address 0x%02x", msg.message_type, msg.address
                    )
                    decoded[decoder] = None
            typed = decoded[decoder]
            if typed is not None:
                stream._push(typed, size)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _read_loop(self) -> None:
        while True:
            try:
                chunk = await self._transport.read()
            except Exception as exc:
                _logger.exception("The transport failed, so the device stopped reading")
                if not isinstance(exc, TransportError):
                    exc = TransportError(str(exc))
                self._fail(exc)
                return
            if not chunk:
                await asyncio.sleep(_IDLE_DELAY)
                continue
            self._framer.feed(chunk)
            for msg in self._framer.frames():
                self._dispatch(msg)

    def _fail(self, exc: Exception, *, log: bool = True) -> None:
        """Report ``exc`` to every pending request and stream, and record it so a later
        request reports it at once instead of waiting for a reply that cannot arrive."""
        self._fault = exc
        pending = [fut for futures in self._pending.values() for fut in futures]
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)
        streams = list(self._streams)
        self._streams = weakref.WeakSet()
        # A closed device ends streams cleanly; a failed transport ends them with the error.
        for stream in streams:
            stream._end(exc if log else None)

    def _dispatch(self, msg: HarpMessage) -> None:
        # Events are unsolicited and never correlate to requests.
        if msg.message_type != MessageType.Event:
            for fut in self._pending.get((msg.address, msg.message_type), ()):
                if not fut.done():
                    fut.set_result(msg)
        self._publish(msg)

    async def _request(self, address: int, message_type: MessageType, frame: bytes) -> HarpMessage:
        if self._fault is not None:
            raise self._fault
        if not self._is_open:
            raise RuntimeError("The device is not open.")
        timeout = self.REPLY_TIMEOUT
        key = (address, message_type)
        fut: asyncio.Future[HarpMessage] = asyncio.get_running_loop().create_future()
        self._pending.setdefault(key, []).append(fut)
        try:
            async with self._write_lock:
                await self._transport.write(frame)
            try:
                async with asyncio.timeout(timeout):
                    reply = await fut
            except TimeoutError as exc:
                raise TimeoutError(
                    f"No reply from device for register address {address} within {timeout}s"
                ) from exc
            if reply.has_error and self.raise_on_error:
                raise DeviceError(reply)
            return reply
        finally:
            futures = self._pending.get(key)
            if futures is not None:
                if fut in futures:
                    futures.remove(fut)
                if not futures:
                    del self._pending[key]
