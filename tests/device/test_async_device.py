import asyncio
import logging
import types
from collections.abc import Callable, Iterable
from unittest import mock

import numpy as np
import pytest

from harp import serial as harp_serial
from harp.device import core
from harp.device.client import (
    AsyncDevice,
    Device,
    DeviceError,
    IAsyncTransport,
    TransportError,
)
from harp.protocol import (
    HarpMessage,
    MessageType,
)
from tests.fixtures import make_frame_from_raw

_U16 = 0x02
"""Payload-type byte of a U16 payload, as the size nibble alone."""

_WAIT = 2.0
"""Seconds a test waits for something that should happen at once, so a bug fails fast."""


class _ScriptedTransport:
    """An async transport replying with whatever ``on_write`` returns for each request.

    Frames are queued from inside ``write``, which runs only once the request is
    registered. ``inject`` pushes unsolicited frames; ``fail`` makes the next read raise.
    """

    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.on_write: Callable[[bytes], Iterable[bytes]] | None = None
        self.opened = 0
        self.closed = 0
        self._inbox: asyncio.Queue[bytes | Exception] = asyncio.Queue()

    def inject(self, *frames: bytes) -> None:
        for frame in frames:
            self._inbox.put_nowait(frame)

    def fail(self) -> None:
        self._inbox.put_nowait(TransportError("simulated transport failure"))

    async def open(self) -> None:
        self.opened += 1

    async def close(self) -> None:
        self.closed += 1

    async def write(self, data: bytes) -> None:
        self.writes.append(data)
        if self.on_write is not None:
            self.inject(*self.on_write(data))

    async def read(self) -> bytes:
        item = await self._inbox.get()
        if isinstance(item, Exception):
            raise item
        return item


class _ShortTimeoutDevice(AsyncDevice[None]):
    """A device that gives up on a reply quickly, so a test never waits five seconds."""

    REPLY_TIMEOUT = 0.5


def _module(name: str, **attrs: object) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.DEVICE_NAME = name
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _who_am_i(value: int, message_type: MessageType = MessageType.Read) -> bytes:
    return core.WhoAmI.format(np.uint16(value), message_type=message_type)


def _reply_who_am_i(value: int) -> Callable[[bytes], Iterable[bytes]]:
    return lambda _: (_who_am_i(value),)


class _Collector:
    """A handler recording the payloads it receives, which a test can wait for."""

    def __init__(self, *, use_async: bool = False) -> None:
        self.received: list[HarpMessage] = []
        self._arrived = asyncio.Event()
        self.use_async = use_async

    def __call__(self, msg: HarpMessage) -> object:
        if self.use_async:
            return self._record_later(msg)
        self._record(msg)
        return None

    async def _record_later(self, msg: HarpMessage) -> None:
        await asyncio.sleep(0)
        self._record(msg)

    def _record(self, msg: HarpMessage) -> None:
        self.received.append(msg)
        self._arrived.set()

    @property
    def payloads(self) -> list[int]:
        return [int(m.payload) for m in self.received]

    async def wait_for(self, count: int) -> None:
        async with asyncio.timeout(_WAIT):
            while len(self.received) < count:
                self._arrived.clear()
                await self._arrived.wait()


async def _settle() -> None:
    """Let the reader task process everything already injected."""
    for _ in range(10):
        await asyncio.sleep(0)


def test_transport_conforms_to_protocol():
    assert isinstance(_ScriptedTransport(), IAsyncTransport)


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------


async def test_async_with_opens_and_closes():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        assert device.is_open
        assert transport.opened == 1
    assert not device.is_open
    assert transport.closed == 1


async def test_await_opens_and_close_is_idempotent():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    assert device.is_open
    await device.close()
    await device.close()
    assert transport.closed == 1


async def test_open_when_open_is_a_noop():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    async with device:
        assert transport.opened == 1


async def test_device_can_reopen():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(9)
    device = _ShortTimeoutDevice(transport)
    async with device:
        pass
    async with device:
        assert int((await device.read(core.WhoAmI)).payload) == 9


async def test_request_before_open_raises():
    with pytest.raises(RuntimeError, match="not open"):
        await _ShortTimeoutDevice(_ScriptedTransport()).read(core.WhoAmI)


async def test_request_after_close_raises_transport_error():
    device = await _ShortTimeoutDevice(_ScriptedTransport())
    await device.close()
    with pytest.raises(TransportError, match="closed"):
        await device.read(core.WhoAmI)


async def test_close_fails_pending_request():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    request = asyncio.create_task(device.read(core.WhoAmI))
    await _settle()
    await device.close()
    with pytest.raises(TransportError, match="closed"):
        await request


async def test_module_property_returns_given_module():
    module = _module("Behavior", WHO_AM_I=0, REGISTER_MAP={})
    assert AsyncDevice(_ScriptedTransport(), module).module is module
    assert AsyncDevice(_ScriptedTransport()).module is None


async def test_invalid_max_buffer_bytes_raises():
    with pytest.raises(ValueError):
        AsyncDevice(_ScriptedTransport(), max_buffer_bytes=0)


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


async def test_whoami_match_opens():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(1216)
    module = _module("Behavior", WHO_AM_I=1216, REGISTER_MAP={})
    async with AsyncDevice(transport, module) as device:
        assert device.is_open
    assert len(transport.writes) == 1


async def test_whoami_mismatch_raises_and_closes():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(7)
    module = _module("Behavior", WHO_AM_I=1216, REGISTER_MAP={})
    device = AsyncDevice(transport, module)
    with pytest.raises(RuntimeError, match="WhoAmI mismatch"):
        await device
    assert not device.is_open
    assert transport.closed == 1


async def test_zero_whoami_skips_validation():
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, _module("Unregistered", WHO_AM_I=0, REGISTER_MAP={})):
        pass
    assert transport.writes == []


# --------------------------------------------------------------------------
# Register access
# --------------------------------------------------------------------------


async def test_read_returns_typed_reply():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(9)
    async with _ShortTimeoutDevice(transport) as device:
        reply = await device.read(core.WhoAmI)
    assert int(reply.payload) == 9
    assert HarpMessage.parse(transport.writes[0]).message_type is MessageType.Read


async def test_write_returns_typed_reply():
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (_who_am_i(5, MessageType.Write),)
    async with _ShortTimeoutDevice(transport) as device:
        reply = await device.write(core.WhoAmI, np.uint16(5))
    assert int(reply.payload) == 5
    assert HarpMessage.parse(transport.writes[0]).message_type is MessageType.Write


async def test_write_reply_does_not_satisfy_read():
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (_who_am_i(7, MessageType.Write), _who_am_i(9))
    async with _ShortTimeoutDevice(transport) as device:
        assert int((await device.read(core.WhoAmI)).payload) == 9


async def test_event_does_not_satisfy_read():
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (_who_am_i(7, MessageType.Event), _who_am_i(9))
    async with _ShortTimeoutDevice(transport) as device:
        assert int((await device.read(core.WhoAmI)).payload) == 9


async def test_timeout_raises():
    async with _ShortTimeoutDevice(_ScriptedTransport()) as device:
        with pytest.raises(TimeoutError, match="No reply"):
            await device.read(core.WhoAmI)
        assert device._pending == {}


async def test_error_reply_raises_device_error():
    frame = make_frame_from_raw(MessageType.Read | 0x08, 0, 255, _U16, b"\x07\x00")
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (frame,)
    async with _ShortTimeoutDevice(transport) as device:
        with pytest.raises(DeviceError) as info:
            await device.read(core.WhoAmI)
    assert info.value.reply.has_error


async def test_error_reply_returned_without_raise_on_error():
    frame = make_frame_from_raw(MessageType.Read | 0x08, 0, 255, _U16, b"\x07\x00")
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (frame,)
    async with AsyncDevice(transport, raise_on_error=False) as device:
        reply = await device.read(core.WhoAmI)
    assert reply.has_error


async def test_concurrent_reads_share_one_reply():
    transport = _ScriptedTransport()
    transport.on_write = lambda _: () if len(transport.writes) == 1 else (_who_am_i(9),)
    async with _ShortTimeoutDevice(transport) as device:
        replies = await asyncio.gather(device.read(core.WhoAmI), device.read(core.WhoAmI))
    assert [int(r.payload) for r in replies] == [9, 9]


async def test_concurrent_requests_do_not_interleave_writes():
    writing = False
    overlapped = False

    class _SlowTransport(_ScriptedTransport):
        async def write(self, data: bytes) -> None:
            nonlocal writing, overlapped
            overlapped |= writing
            writing = True
            await asyncio.sleep(0.01)
            writing = False
            await super().write(data)

    transport = _SlowTransport()
    transport.on_write = _reply_who_am_i(9)
    async with _ShortTimeoutDevice(transport) as device:
        await asyncio.gather(*(device.read(core.WhoAmI) for _ in range(4)))
    assert not overlapped
    assert len(transport.writes) == 4


async def test_cancelled_request_leaves_late_reply_unclaimed():
    # The late reply to a cancelled read must not answer the next read, and still
    # reaches subscriptions observing read replies.
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        replies = _Collector()
        device.subscribe(core.WhoAmI, replies, message_types=MessageType.Read)
        request = asyncio.create_task(device.read(core.WhoAmI))
        await _settle()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert device._pending == {}

        transport.inject(_who_am_i(7))  # the late reply to the cancelled read
        await _settle()
        transport.on_write = _reply_who_am_i(9)
        assert int((await device.read(core.WhoAmI)).payload) == 9
        await replies.wait_for(2)
    assert replies.payloads == [7, 9]


async def test_cancelled_request_keeps_write_lock_until_frame_is_written():
    # A transport may keep writing after the request awaiting it is cancelled (the
    # serial transport writes from a worker thread), so the next frame must wait.
    events: list[str] = []
    release = asyncio.Event()

    class _SlowTransport(_ScriptedTransport):
        async def write(self, data: bytes) -> None:
            events.append(f"start {len(self.writes)}")
            if not self.writes:
                await release.wait()
            events.append(f"end {len(self.writes)}")
            await super().write(data)

    transport = _SlowTransport()
    async with _ShortTimeoutDevice(transport) as device:
        first = asyncio.create_task(device.read(core.WhoAmI))
        await _settle()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        transport.on_write = _reply_who_am_i(9)
        second = asyncio.create_task(device.read(core.WhoAmI))
        await _settle()
        assert events == ["start 0"]  # the second frame waits for the first
        release.set()
        assert int((await second).payload) == 9
    assert events == ["start 0", "end 0", "start 1", "end 1"]


def test_device_can_reopen_on_another_event_loop():
    transport = _ScriptedTransport()
    device = _ShortTimeoutDevice(transport)

    async def session() -> int:
        transport._inbox = asyncio.Queue()
        transport.on_write = _reply_who_am_i(9)
        async with device:
            events = _Collector()
            device.subscribe(core.WhoAmI, events)
            transport.inject(_who_am_i(1, MessageType.Event))
            await events.wait_for(1)
            return int((await device.read(core.WhoAmI)).payload)

    assert asyncio.run(session()) == 9
    assert asyncio.run(session()) == 9


# --------------------------------------------------------------------------
# Transport failure
# --------------------------------------------------------------------------


async def test_transport_failure_faults_pending_read():
    transport = _ScriptedTransport()
    transport.on_write = lambda _: (transport.fail(), ())[1]
    async with _ShortTimeoutDevice(transport) as device:
        with pytest.raises(TransportError, match="simulated"):
            await device.read(core.WhoAmI)


async def test_read_after_transport_failure_raises_at_once():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        transport.fail()
        await _settle()
        with pytest.raises(TransportError, match="simulated"):
            await device.read(core.WhoAmI)
    assert transport.writes == []


async def test_events_still_delivered_after_transport_failure():
    # As on the synchronous device, a failure stops reading but not the handlers, so
    # messages read before it still reach them.
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe(core.WhoAmI, events)
        transport.inject(_who_am_i(3, MessageType.Event))
        transport.fail()
        await events.wait_for(1)
    assert events.payloads == [3]


async def test_unexpected_transport_exception_is_reported_as_transport_error():
    class _BrokenTransport(_ScriptedTransport):
        async def read(self) -> bytes:
            raise OSError("port vanished")

    async with _ShortTimeoutDevice(_BrokenTransport()) as device:
        await _settle()
        with pytest.raises(TransportError, match="port vanished"):
            await device.read(core.WhoAmI)


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------


@pytest.mark.parametrize("use_async", [False, True], ids=["plain", "async"])
async def test_subscribe_delivers_typed_events(use_async: bool):
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector(use_async=use_async)
        device.subscribe(core.WhoAmI, events)
        transport.inject(_who_am_i(3, MessageType.Event))
        await events.wait_for(1)
    assert events.payloads == [3]
    assert events.received[0].message_type is MessageType.Event


async def test_subscribe_filters_register_and_message_type():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe(core.WhoAmI, events)
        transport.inject(
            core.TimestampSeconds.format(np.uint32(1), message_type=MessageType.Event),
            _who_am_i(1),  # a read reply, filtered out by default
            _who_am_i(2, MessageType.Event),
        )
        await events.wait_for(1)
        await _settle()
    assert events.payloads == [2]


async def test_subscribe_with_message_types_includes_replies():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(4)
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe(core.WhoAmI, events, message_types=(MessageType.Event, MessageType.Read))
        await device.read(core.WhoAmI)
        await events.wait_for(1)
    assert events.payloads == [4]


async def test_handlers_run_in_subscription_order():
    transport = _ScriptedTransport()
    order: list[str] = []
    async with _ShortTimeoutDevice(transport) as device:
        done = _Collector()
        device.subscribe(core.WhoAmI, lambda _: order.append("first"))

        async def second(_: HarpMessage) -> None:
            await asyncio.sleep(0.01)
            order.append("second")

        device.subscribe(core.WhoAmI, second)
        device.subscribe_all(lambda _: order.append("all"))
        device.subscribe(core.WhoAmI, done)
        transport.inject(_who_am_i(1, MessageType.Event), _who_am_i(2, MessageType.Event))
        await done.wait_for(2)
        await _settle()
    assert order == ["first", "second", "all"] * 2


async def test_subscribe_all_is_raw_and_covers_every_register():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe_all(events)
        transport.inject(
            _who_am_i(1, MessageType.Event),
            core.TimestampSeconds.format(np.uint32(5), message_type=MessageType.Event),
        )
        await events.wait_for(2)
    assert [m.address for m in events.received] == [
        core.WhoAmI.address,
        core.TimestampSeconds.address,
    ]


async def test_unsubscribe_stops_delivery():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events, sentinel = _Collector(), _Collector()
        with device.subscribe(core.WhoAmI, events):
            transport.inject(_who_am_i(1, MessageType.Event))
            await events.wait_for(1)
        device.subscribe_all(sentinel)
        transport.inject(_who_am_i(2, MessageType.Event))
        await sentinel.wait_for(1)
    assert events.payloads == [1]
    assert device._subscriptions == {}


async def test_async_handler_can_call_into_the_device():
    # Handlers run on their own task, so awaiting a request from one does not
    # deadlock against the reader that must deliver its reply.
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(9)
    replies: list[int] = []
    async with _ShortTimeoutDevice(transport) as device:
        done = asyncio.Event()

        async def handler(_: HarpMessage) -> None:
            replies.append(int((await device.read(core.WhoAmI)).payload))
            done.set()

        device.subscribe(core.TimestampSeconds, handler)
        transport.inject(core.TimestampSeconds.format(np.uint32(1), message_type=MessageType.Event))
        async with asyncio.timeout(_WAIT):
            await done.wait()
    assert replies == [9]


async def test_handler_exception_is_logged_and_delivery_continues(
    caplog: pytest.LogCaptureFixture,
):
    transport = _ScriptedTransport()

    async def broken(_: HarpMessage) -> None:
        raise ValueError("boom")

    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe(core.WhoAmI, broken)
        device.subscribe(core.WhoAmI, events)
        with caplog.at_level(logging.ERROR):
            transport.inject(_who_am_i(1, MessageType.Event), _who_am_i(2, MessageType.Event))
            await events.wait_for(2)
    assert "raised" in caplog.text


async def test_decode_failure_is_logged_and_skipped(caplog: pytest.LogCaptureFixture):
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events = _Collector()
        device.subscribe(core.WhoAmI, events)
        wrong_type = make_frame_from_raw(MessageType.Event, core.WhoAmI.address, 255, 0x01, b"\x01")
        with caplog.at_level(logging.ERROR):
            transport.inject(wrong_type, _who_am_i(2, MessageType.Event))
            await events.wait_for(1)
    assert events.payloads == [2]
    assert "Failed to parse" in caplog.text


async def test_subscription_made_before_open_receives_first_messages():
    transport = _ScriptedTransport()
    device = _ShortTimeoutDevice(transport)
    events = _Collector()
    device.subscribe(core.WhoAmI, events)
    transport.inject(_who_am_i(1, MessageType.Event))
    async with device:
        await events.wait_for(1)


async def test_close_lets_handlers_finish_queued_messages_and_clears_subscriptions():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    events = _Collector(use_async=True)
    device.subscribe(core.WhoAmI, events)
    device.subscribe_all(lambda _: None)
    transport.inject(*(_who_am_i(i, MessageType.Event) for i in range(3)))
    await asyncio.sleep(0)  # let the reader queue them
    await _settle()
    await device.close()
    assert events.payloads == [0, 1, 2]
    assert device._subscriptions == {} and device._catch_all == []


async def test_handler_can_close_the_device():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    closed = asyncio.Event()

    async def close_on_event(_: HarpMessage) -> None:
        await device.close()
        closed.set()

    device.subscribe(core.WhoAmI, close_on_event)
    transport.inject(_who_am_i(1, MessageType.Event))
    async with asyncio.timeout(_WAIT):
        await closed.wait()
    assert not device.is_open
    assert transport.closed == 1


# --------------------------------------------------------------------------
# Buffering
# --------------------------------------------------------------------------


def _events(count: int) -> list[bytes]:
    return [_who_am_i(i, MessageType.Event) for i in range(count)]


async def _blocked_handler(device: AsyncDevice) -> tuple[_Collector, asyncio.Event]:
    """Subscribe a handler that holds the first message until released."""
    events = _Collector()
    release = asyncio.Event()

    async def handler(msg: HarpMessage) -> None:
        if not events.received:
            await release.wait()
        events(msg)

    device.subscribe(core.WhoAmI, handler)
    return events, release


async def test_queue_is_unbounded_by_default():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        events, release = await _blocked_handler(device)
        transport.inject(*_events(1000))
        await _settle()
        release.set()
        await events.wait_for(1000)
    assert events.payloads == list(range(1000))
    assert device.dropped_messages == 0


async def test_queue_cap_drops_oldest(caplog: pytest.LogCaptureFixture):
    frame_size = len(_who_am_i(0))
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, max_buffer_bytes=3 * frame_size) as device:
        events, release = await _blocked_handler(device)
        with caplog.at_level(logging.WARNING):
            transport.inject(_who_am_i(0, MessageType.Event))
            await _settle()  # the handler now holds message 0
            transport.inject(*_events(10)[1:])
            await _settle()
        release.set()
        await events.wait_for(4)
        await _settle()
    assert events.payloads == [0, 7, 8, 9]
    assert device.dropped_messages == 6
    assert caplog.text.count("oldest were dropped") == 1


async def test_newest_message_is_kept_even_when_larger_than_cap():
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, max_buffer_bytes=1) as device:
        events, release = await _blocked_handler(device)
        transport.inject(_who_am_i(0, MessageType.Event))
        await _settle()
        transport.inject(*_events(3)[1:])
        await _settle()
        release.set()
        await events.wait_for(2)
    assert events.payloads == [0, 2]
    assert device.dropped_messages == 1


# --------------------------------------------------------------------------
# Serial factory and transport
# --------------------------------------------------------------------------


class _MyAsyncDevice(AsyncDevice[None]):
    pass


def test_open_device_async_with_module_returns_unopened_device():
    module = _module("Behavior", WHO_AM_I=1216, REGISTER_MAP={})
    device = harp_serial.open_device_async(module, port="COM9", max_buffer_bytes=100)
    assert type(device) is AsyncDevice
    assert device.module is module
    assert not device.is_open
    assert device.max_buffer_bytes == 100
    assert isinstance(device._transport, harp_serial.AsyncSerialTransport)


def test_open_device_async_with_subclass_and_none():
    assert type(harp_serial.open_device_async(_MyAsyncDevice, port="COM9")) is _MyAsyncDevice
    assert harp_serial.open_device_async(port="COM9").module is None


def test_open_device_async_rejects_sync_device_subclass():
    with pytest.raises(TypeError, match="AsyncDevice"):
        harp_serial.open_device_async(Device, port="COM9")  # type: ignore[call-overload]


class _FakeSerial:
    """Stands in for ``serial.Serial``, serving bytes queued with ``feed``."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.dtr = False
        self.closed = False
        self.written: list[bytes] = []
        self._chunks: list[bytes] = []
        self.error: Exception | None = None

    @property
    def in_waiting(self) -> int:
        if self.error is not None:
            raise self.error
        return len(self._chunks[0]) if self._chunks else 0

    def read(self, size: int) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        import time

        time.sleep(0.005)
        return b""

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


async def test_async_serial_transport_roundtrip():
    fake = _FakeSerial()
    with mock.patch("serial.Serial", return_value=fake):
        transport = harp_serial.AsyncSerialTransport("COM9")
        assert isinstance(transport, IAsyncTransport)
        await transport.open()
        assert fake.dtr
        fake._chunks.append(b"\x01\x02")
        async with asyncio.timeout(_WAIT):
            assert await transport.read() == b"\x01\x02"
        await transport.write(b"\x03")
        await transport.close()
    assert fake.written == [b"\x03"]
    assert fake.closed and not fake.dtr


async def test_async_serial_transport_reports_failure():
    import serial

    fake = _FakeSerial()
    with mock.patch("serial.Serial", return_value=fake):
        transport = harp_serial.AsyncSerialTransport("COM9")
        await transport.open()
        fake.error = serial.SerialException("unplugged")
        with pytest.raises(TransportError, match="unplugged"):
            async with asyncio.timeout(_WAIT):
                await transport.read()
        await transport.close()


async def test_async_serial_transport_open_failure():
    import serial

    with mock.patch("serial.Serial", side_effect=serial.SerialException("busy")):
        with pytest.raises(TransportError, match="busy"):
            await harp_serial.AsyncSerialTransport("COM9").open()
