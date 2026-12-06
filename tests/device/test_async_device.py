import asyncio
import gc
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
    MessageStream,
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


async def _next(stream: MessageStream) -> HarpMessage:
    async with asyncio.timeout(_WAIT):
        return await anext(stream)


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
    # reaches streams observing read replies.
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        replies = device.events(core.WhoAmI, message_types=MessageType.Read)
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

        assert int((await _next(replies)).payload) == 7
        assert int((await _next(replies)).payload) == 9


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


async def test_transport_failure_ends_streams_with_error_after_draining():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(_who_am_i(3, MessageType.Event))
        transport.fail()
        assert int((await _next(stream)).payload) == 3
        with pytest.raises(TransportError):
            await _next(stream)
        late = device.events(core.WhoAmI)
        with pytest.raises(TransportError):
            await _next(late)


async def test_unexpected_transport_exception_is_reported_as_transport_error():
    class _BrokenTransport(_ScriptedTransport):
        async def read(self) -> bytes:
            raise OSError("port vanished")

    async with _ShortTimeoutDevice(_BrokenTransport()) as device:
        await _settle()
        with pytest.raises(TransportError, match="port vanished"):
            await device.read(core.WhoAmI)


# --------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------


async def test_events_are_typed():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(_who_am_i(3, MessageType.Event))
        msg = await _next(stream)
    assert int(msg.payload) == 3
    assert msg.message_type is MessageType.Event


async def test_events_filter_register_and_message_type():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(
            core.TimestampSeconds.format(np.uint32(1), message_type=MessageType.Event),
            _who_am_i(1),  # a read reply, filtered out by default
            _who_am_i(2, MessageType.Event),
        )
        assert int((await _next(stream)).payload) == 2


async def test_events_with_message_types_include_replies():
    transport = _ScriptedTransport()
    transport.on_write = _reply_who_am_i(4)
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI, message_types=(MessageType.Event, MessageType.Read))
        await device.read(core.WhoAmI)
        assert int((await _next(stream)).payload) == 4


async def test_subscribers_are_independent():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        first = device.events(core.WhoAmI)
        second = device.events(core.WhoAmI)
        transport.inject(_who_am_i(1, MessageType.Event), _who_am_i(2, MessageType.Event))
        assert [int((await _next(first)).payload) for _ in range(2)] == [1, 2]
        assert [int((await _next(second)).payload) for _ in range(2)] == [1, 2]


async def test_messages_stream_is_raw_and_covers_every_register():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.messages()
        transport.inject(
            _who_am_i(1, MessageType.Event),
            core.TimestampSeconds.format(np.uint32(5), message_type=MessageType.Event),
        )
        addresses = [(await _next(stream)).address for _ in range(2)]
    assert addresses == [core.WhoAmI.address, core.TimestampSeconds.address]


async def test_stream_created_before_open_receives_first_messages():
    transport = _ScriptedTransport()
    device = _ShortTimeoutDevice(transport)
    stream = device.events(core.WhoAmI)
    transport.inject(_who_am_i(1, MessageType.Event))
    async with device:
        assert int((await _next(stream)).payload) == 1


async def test_no_message_missed_between_creation_and_first_wait():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(_who_am_i(1, MessageType.Event))
        await _settle()  # delivered before anyone waits
        assert int((await _next(stream)).payload) == 1


async def test_async_for_ends_when_device_closes():
    transport = _ScriptedTransport()
    device = await _ShortTimeoutDevice(transport)
    received: list[int] = []
    stream = device.events(core.WhoAmI)

    async def consume() -> None:
        async for msg in stream:
            received.append(int(msg.payload))

    consumer = asyncio.create_task(consume())
    transport.inject(_who_am_i(1, MessageType.Event))
    await _settle()
    await device.close()
    async with asyncio.timeout(_WAIT):
        await consumer
    assert received == [1]


async def test_stream_after_close_is_empty():
    device = await _ShortTimeoutDevice(_ScriptedTransport())
    await device.close()
    with pytest.raises(StopAsyncIteration):
        await _next(device.events(core.WhoAmI))


async def test_aclose_unsubscribes():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        async with device.events(core.WhoAmI) as stream:
            assert stream in device._streams
        assert stream.closed
        assert stream not in device._streams


async def test_break_from_async_for_unsubscribes():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        transport.inject(_who_am_i(1, MessageType.Event))
        async for _ in device.events(core.WhoAmI):
            break
        gc.collect()
        assert len(device._streams) == 0


async def test_decode_failure_is_logged_and_skipped(caplog: pytest.LogCaptureFixture):
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        wrong_type = make_frame_from_raw(MessageType.Event, core.WhoAmI.address, 255, 0x01, b"\x01")
        with caplog.at_level(logging.ERROR):
            transport.inject(wrong_type, _who_am_i(2, MessageType.Event))
            assert int((await _next(stream)).payload) == 2
    assert "Failed to parse" in caplog.text


# --------------------------------------------------------------------------
# Buffering
# --------------------------------------------------------------------------


def _events(count: int) -> list[bytes]:
    return [_who_am_i(i, MessageType.Event) for i in range(count)]


async def test_buffer_is_unbounded_by_default():
    transport = _ScriptedTransport()
    async with _ShortTimeoutDevice(transport) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(*_events(1000))
        await _settle()
        received = [int((await _next(stream)).payload) for _ in range(1000)]
    assert received == list(range(1000))
    assert stream.dropped == 0


async def test_buffer_cap_drops_oldest(caplog: pytest.LogCaptureFixture):
    frame_size = len(_who_am_i(0))
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, max_buffer_bytes=3 * frame_size) as device:
        stream = device.events(core.WhoAmI)
        with caplog.at_level(logging.WARNING):
            transport.inject(*_events(10))
            await _settle()
        assert stream.dropped == 7
        assert [int((await _next(stream)).payload) for _ in range(3)] == [7, 8, 9]
    assert caplog.text.count("dropped its oldest") == 1


async def test_buffer_cap_override_per_stream():
    frame_size = len(_who_am_i(0))
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, max_buffer_bytes=frame_size) as device:
        capped = device.events(core.WhoAmI)
        unbounded = device.events(core.WhoAmI, max_buffer_bytes=None)
        wider = device.messages(max_buffer_bytes=2 * frame_size)
        transport.inject(*_events(5))
        await _settle()
    assert (capped.dropped, unbounded.dropped, wider.dropped) == (4, 0, 3)


async def test_newest_message_is_kept_even_when_larger_than_cap():
    transport = _ScriptedTransport()
    async with AsyncDevice(transport, max_buffer_bytes=1) as device:
        stream = device.events(core.WhoAmI)
        transport.inject(*_events(2))
        await _settle()
        assert int((await _next(stream)).payload) == 1
    assert stream.dropped == 1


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
