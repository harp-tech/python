"""Transport-agnostic asynchronous Harp device."""

from collections import deque
from collections.abc import Awaitable, Callable, Generator
from typing import Any, ClassVar, Generic, Self, TypeVar, overload

import asyncio
import inspect
import logging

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
from ._device import Subscription
from ._framer import HarpFramer
from ._transport import IAsyncTransport, TransportError

M = TypeVar("M", bound="DeviceModuleLike | None")
P = TypeVar("P")

_logger = logging.getLogger(__name__)

AsyncEventHandler = Callable[[HarpMessage[P]], Awaitable[None] | None]
"""A callback, plain or ``async``, receiving a message typed by the payload of a
specific register."""

_CLOSE_TIMEOUT = 2.0
"""Seconds :meth:`AsyncDevice.close` waits for handlers to finish the queued messages."""


class AsyncDevice(Generic[M]):
    """Harp device protocol logic over an :class:`~harp.device.client.IAsyncTransport`,
    for use from :mod:`asyncio` without blocking the event loop.

    The asynchronous counterpart of :class:`~harp.device.client.Device`, with the same
    methods: :meth:`read` and :meth:`write` take a register class and are awaited, and
    :meth:`subscribe` and :meth:`subscribe_all` register handlers for the messages the
    device sends. Open it with ``async with``, or by awaiting it (or :meth:`open`) and
    closing it with :meth:`close`::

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
    not mistaken for the reply to a later request, and still reaches the subscriptions
    that observe its message type.

    Messages wait in a queue until the handlers have been called with them. By default
    the queue grows without bound. With ``max_buffer_bytes`` set, the oldest messages
    are dropped once the queued frames exceed that many bytes (the newest message is
    always kept), each drop is counted in :attr:`dropped_messages`, and a warning is
    logged on the first drop.

    The device is not thread-safe: call its methods from the thread running the event
    loop it was opened on. A closed device may be reopened on another event loop.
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
        """The largest size, in bytes, of the messages waiting for handlers, or ``None``
        for no bound."""
        self.dropped_messages = 0
        """The number of messages dropped before reaching handlers, as the queue was full."""
        self._framer = HarpFramer()
        self._pending: dict[tuple[int, MessageType], list[asyncio.Future[HarpMessage]]] = {}
        # A frame is one transport write, and writes from concurrent requests must not
        # interleave on the wire, or neither frame reaches the device intact.
        self._write_lock = asyncio.Lock()
        self._fault: Exception | None = None
        self._is_open = False
        self._reader: asyncio.Task[None] | None = None

        # Event subscriptions, delivered by a task of their own (see _event_loop).
        self._subscriptions: dict[int, list[Subscription]] = {}
        self._registers: dict[int, type[RegisterBase[Any]]] = {}
        self._catch_all: list[Subscription] = []
        self._events: deque[tuple[HarpMessage, int]] = deque()
        self._events_size = 0
        self._events_ready = asyncio.Event()
        self._closing = False
        self._event_task: asyncio.Task[None] | None = None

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
        # Bound to the running loop, so a device can be reopened from another one.
        self._write_lock = asyncio.Lock()
        self._events_ready = asyncio.Event()
        self._is_open = True
        self._closing = False
        self._events.clear()
        self._events_size = 0
        self._event_task = asyncio.create_task(
            self._event_loop(), name=f"{type(self).__name__}-events"
        )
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
        """Stop reading, fail pending requests, let handlers finish the queued messages,
        close the transport and remove every subscription. Idempotent."""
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
        self._fail(TransportError("The device was closed."))
        events, self._event_task = self._event_task, None
        self._closing = True
        self._events_ready.set()
        # A handler may close the device, and must not wait for its own task.
        if events is not None and events is not asyncio.current_task():
            try:
                await asyncio.wait_for(events, _CLOSE_TIMEOUT)
            except TimeoutError:
                _logger.warning("Event handlers did not finish within %ss", _CLOSE_TIMEOUT)
        await self._transport.close()
        self._subscriptions.clear()
        self._registers.clear()
        self._catch_all.clear()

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
    # Events
    # ------------------------------------------------------------------

    def subscribe(
        self,
        register: type[RegisterBase[P]],
        handler: AsyncEventHandler[P],
        *,
        message_types: MessageTypeFilter = MessageType.Event,
    ) -> Subscription:
        """Call ``handler`` with a :class:`~harp.protocol.HarpMessage` typed by the
        payload of ``register``, each time the device emits a message for it.

        As for :meth:`Device.subscribe <harp.device.client.Device.subscribe>`, only
        unsolicited ``Event`` messages are delivered by default; pass ``message_types``
        to also observe ``Read``/``Write`` replies.

        ``handler`` is a plain function or an ``async`` one, which is awaited. Handlers
        run on a single task, shared by *all* subscribers and separate from the one
        reading the device, so an ``async`` handler may await :meth:`read`/:meth:`write`.
        As on the synchronous device, handlers are invoked **sequentially, in
        subscription order, one message at a time**, so a slow handler delays every
        other subscriber. Unlike there, a plain handler that blocks also blocks the
        event loop, and with it every request: keep handlers quick, and run blocking
        work with :func:`asyncio.to_thread`.

        Returns a :class:`~harp.device.client.Subscription`; call
        :meth:`~harp.device.client.Subscription.unsubscribe` to stop.
        """
        sub = Subscription(self, register.address, handler, normalize_message_types(message_types))
        self._subscriptions.setdefault(register.address, []).append(sub)
        self._registers[register.address] = register
        return sub

    def subscribe_all(
        self,
        handler: Callable[[HarpMessage], Awaitable[None] | None],
        *,
        message_types: MessageTypeFilter = MessageType.Event,
    ) -> Subscription:
        """Call ``handler`` with the raw :class:`~harp.protocol.HarpMessage` for every
        message, regardless of address, whose type is in ``message_types`` (default:
        ``Event`` only). See :meth:`subscribe` for scheduling and cancellation."""
        sub = Subscription(self, None, handler, normalize_message_types(message_types))
        self._catch_all.append(sub)
        return sub

    def _remove_subscription(self, sub: Subscription) -> None:
        if sub._address is None:
            if sub in self._catch_all:
                self._catch_all.remove(sub)
            return
        subs = self._subscriptions.get(sub._address)
        if subs is not None:
            if sub in subs:
                subs.remove(sub)
            if not subs:
                del self._subscriptions[sub._address]
                self._registers.pop(sub._address, None)

    def _enqueue(self, msg: HarpMessage) -> None:
        """Queue ``msg`` for the handlers, dropping the oldest past the bound. Never blocks."""
        size = len(msg.bytes)
        self._events.append((msg, size))
        self._events_size += size
        cap = self.max_buffer_bytes
        if cap is not None:
            while self._events_size > cap and len(self._events) > 1:
                _, dropped = self._events.popleft()
                self._events_size -= dropped
                if self.dropped_messages == 0:
                    _logger.warning(
                        "More than %d bytes of messages waited for handlers, so the oldest "
                        "were dropped; keep handlers quick or raise max_buffer_bytes.",
                        cap,
                    )
                self.dropped_messages += 1
        self._events_ready.set()

    async def _event_loop(self) -> None:
        while True:
            while not self._events:
                if self._closing:
                    return
                self._events_ready.clear()
                await self._events_ready.wait()
            msg, size = self._events.popleft()
            self._events_size -= size
            await self._deliver_event(msg)

    async def _deliver_event(self, msg: HarpMessage) -> None:
        subs = list(self._subscriptions.get(msg.address, ()))
        register = self._registers.get(msg.address)
        catch_all = list(self._catch_all)

        matching = [s for s in subs if msg.message_type in s._message_types]
        if matching and register is not None:
            try:
                typed = msg.decode(register)
            except Exception:
                _logger.exception(
                    "Failed to parse %r for address 0x%02x", msg.message_type, msg.address
                )
            else:
                for sub in matching:
                    await self._safe_call(sub._handler, typed)

        for sub in catch_all:
            if msg.message_type in sub._message_types:
                await self._safe_call(sub._handler, msg)

    @staticmethod
    async def _safe_call(handler: Callable[[Any], Any], arg: Any) -> None:
        try:
            result = handler(arg)
            if inspect.isawaitable(result):
                await result
        except Exception:
            _logger.exception("Event handler %r raised", handler)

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
                # Allowed only while the transport closes; yield rather than spin.
                await asyncio.sleep(0)
                continue
            self._framer.feed(chunk)
            for msg in self._framer.frames():
                self._dispatch(msg)

    def _fail(self, exc: Exception) -> None:
        """Report ``exc`` to every pending request, and record it so a later request
        reports it at once instead of waiting for a reply that cannot arrive."""
        self._fault = exc
        pending = [fut for futures in self._pending.values() for fut in futures]
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    def _dispatch(self, msg: HarpMessage) -> None:
        # Events are unsolicited and never correlate to requests.
        if msg.message_type != MessageType.Event:
            for fut in self._pending.get((msg.address, msg.message_type), ()):
                if not fut.done():
                    fut.set_result(msg)
        self._enqueue(msg)

    async def _write_frame(self, frame: bytes) -> None:
        """Write ``frame``, holding the write lock until the transport is done with it.

        A transport may finish writing after the request awaiting it is cancelled, as
        :class:`~harp.serial.AsyncSerialTransport` does from a worker thread. The lock
        is therefore released when the write itself completes rather than when this
        coroutine exits, so a cancelled request returns at once without letting the
        next frame interleave with this one.
        """
        lock = self._write_lock
        await lock.acquire()
        write = asyncio.ensure_future(self._transport.write(frame))

        def release(done: asyncio.Future[None]) -> None:
            lock.release()
            if not done.cancelled():
                done.exception()  # retrieved, so a failure is not reported as unhandled

        write.add_done_callback(release)
        await asyncio.shield(write)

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
            await self._write_frame(frame)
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
