"""Serial transport and factory for Harp devices."""

from typing import TypeVar, overload

import asyncio
import threading

import serial

from harp.device.client import AsyncDevice, Device, TransportError
from harp.device.schema import DeviceModuleLike

DEFAULT_BAUDRATE: int = 1_000_000

D = TypeVar("D", bound=Device)
AD = TypeVar("AD", bound=AsyncDevice)
M = TypeVar("M", bound=DeviceModuleLike)


class SerialTransport:
    """A serial-port :class:`~harp.device.client.ITransport` (structural conformance)."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE) -> None:
        self._port = port
        self._baudrate = baudrate
        self._serial: serial.Serial | None = None

    def open(self) -> None:
        try:
            self._serial = serial.Serial(self._port, self._baudrate, timeout=0.1)
            self._serial.dtr = True
        except serial.SerialException as exc:
            raise TransportError(f"Failed to open serial port {self._port!r}: {exc}") from exc

    def write(self, data: bytes) -> None:
        assert self._serial is not None
        try:
            self._serial.write(data)
        except serial.SerialException as exc:
            raise TransportError(str(exc)) from exc

    def read(self) -> bytes:
        assert self._serial is not None
        try:
            waiting = self._serial.in_waiting
            return self._serial.read(waiting if waiting > 0 else 1)
        except serial.SerialException as exc:
            raise TransportError(str(exc)) from exc

    def close(self) -> None:
        if self._serial is None:
            return
        try:
            self._serial.dtr = False
        except Exception:
            pass
        self._serial.close()


@overload
def open_device(
    device_or_module: type[D],
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
) -> D: ...


@overload
def open_device(
    device_or_module: M,
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
) -> Device[M]: ...


@overload
def open_device(
    device_or_module: None = ...,
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
) -> Device[None]: ...


def open_device(
    device_or_module: DeviceModuleLike | type[D] | None = None,
    *,
    port: str,
    baudrate: int = DEFAULT_BAUDRATE,
    raise_on_error: bool = True,
) -> Device:
    """Build a :class:`~harp.device.client.Device` over a serial transport and open it.

    Accepts either a device module or a :class:`~harp.device.client.Device` subclass:

    - **Module** (preferred): validates identity on open::

        from harp.device import behavior, core

        with open_device(behavior, port="COM3") as dev:
            dev.read(core.WhoAmI)           # a core register
            dev.read(behavior.AnalogData)   # declared by the schema

    - **Device subclass**: instantiates the subclass directly, preserving its type::

        with open_device(MyBehavior, port="COM3") as dev:
            dev.arm()   # method defined on MyBehavior

    Omit the first argument for schema-free access, which skips the identity check.

    Like the builtin :func:`open`, the returned device is already connected; use it
    directly or in a ``with`` block for guaranteed close.
    """
    transport = SerialTransport(port, baudrate)
    if isinstance(device_or_module, type):
        return device_or_module(transport, raise_on_error=raise_on_error).open()
    return Device(transport, device_or_module, raise_on_error=raise_on_error).open()


class AsyncSerialTransport:
    """A serial-port :class:`~harp.device.client.IAsyncTransport` (structural conformance).

    pyserial blocks, so a background thread reads the port and hands the bytes to the
    event loop, and writes run in the default executor. Neither blocks the loop.
    """

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE) -> None:
        self._port = port
        self._baudrate = baudrate
        self._serial: serial.Serial | None = None
        self._inbox: asyncio.Queue[bytes | Exception] = asyncio.Queue()
        self._thread: threading.Thread | None = None
        self._running = False

    async def open(self) -> None:
        loop = asyncio.get_running_loop()
        self._inbox = asyncio.Queue()
        try:
            self._serial = await asyncio.to_thread(self._open_port)
        except serial.SerialException as exc:
            raise TransportError(f"Failed to open serial port {self._port!r}: {exc}") from exc
        self._running = True
        self._thread = threading.Thread(
            target=self._read_port, args=(loop, self._serial), daemon=True, name="harp-serial"
        )
        self._thread.start()

    def _open_port(self) -> serial.Serial:
        port = serial.Serial(self._port, self._baudrate, timeout=0.1)
        port.dtr = True
        return port

    def _read_port(self, loop: asyncio.AbstractEventLoop, port: serial.Serial) -> None:
        while self._running:
            try:
                waiting = port.in_waiting
                chunk = port.read(waiting if waiting > 0 else 1)
            except Exception as exc:  # serial.SerialException, or OSError on some platforms
                if self._running:
                    self._hand_over(loop, TransportError(str(exc)))
                return
            if chunk:
                self._hand_over(loop, chunk)

    def _hand_over(self, loop: asyncio.AbstractEventLoop, item: bytes | Exception) -> None:
        try:
            loop.call_soon_threadsafe(self._inbox.put_nowait, item)
        except RuntimeError:  # the loop is closed
            self._running = False

    async def write(self, data: bytes) -> None:
        port = self._serial
        if port is None:
            raise TransportError(f"Serial port {self._port!r} is not open.")
        try:
            await asyncio.to_thread(port.write, data)
        except serial.SerialException as exc:
            raise TransportError(str(exc)) from exc

    async def read(self) -> bytes:
        if self._serial is None:
            raise TransportError(f"Serial port {self._port!r} is not open.")
        item = await self._inbox.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        port, self._serial = self._serial, None
        if port is None:
            return
        self._running = False
        thread, self._thread = self._thread, None
        if thread is not None:
            await asyncio.to_thread(thread.join, 2.0)
        self._inbox.put_nowait(b"")  # wake a pending read
        try:
            port.dtr = False
        except Exception:
            pass
        port.close()


@overload
def open_device_async(
    device_or_module: type[AD],
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
    max_buffer_bytes: int | None = ...,
) -> AD: ...


@overload
def open_device_async(
    device_or_module: M,
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
    max_buffer_bytes: int | None = ...,
) -> AsyncDevice[M]: ...


@overload
def open_device_async(
    device_or_module: None = ...,
    *,
    port: str,
    baudrate: int = ...,
    raise_on_error: bool = ...,
    max_buffer_bytes: int | None = ...,
) -> AsyncDevice[None]: ...


def open_device_async(
    device_or_module: DeviceModuleLike | type[AD] | None = None,
    *,
    port: str,
    baudrate: int = DEFAULT_BAUDRATE,
    raise_on_error: bool = True,
    max_buffer_bytes: int | None = None,
) -> AsyncDevice:
    """Build an :class:`~harp.device.client.AsyncDevice` over a serial transport.

    The asynchronous counterpart of :func:`open_device`, taking the same arguments: a
    device module (preferred, validates identity on open), an
    :class:`~harp.device.client.AsyncDevice` subclass, or nothing for schema-free
    access. The device opens when entering ``async with``, or when awaited::

        from harp.device import behavior, core

        async with open_device_async(behavior, port="COM3") as dev:
            await dev.read(core.WhoAmI)

        dev = await open_device_async(behavior, port="COM3")
        try:
            await dev.read(behavior.AnalogData)
        finally:
            await dev.close()

    A subclass of the synchronous :class:`~harp.device.client.Device` cannot be
    passed: methods it defines call the blocking :meth:`~harp.device.client.Device.read`
    and :meth:`~harp.device.client.Device.write`, so write an ``AsyncDevice`` subclass
    with ``async`` methods instead.

    ``raise_on_error`` and ``max_buffer_bytes`` are passed to the device, as described
    on :class:`~harp.device.client.AsyncDevice`.
    """
    transport = AsyncSerialTransport(port, baudrate)
    if isinstance(device_or_module, type):
        if not issubclass(device_or_module, AsyncDevice):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(
                f"{device_or_module.__name__} is not an AsyncDevice subclass; pass a device "
                "module, or write an AsyncDevice subclass."
            )
        return device_or_module(
            transport,
            raise_on_error=raise_on_error,
            max_buffer_bytes=max_buffer_bytes,
        )
    return AsyncDevice(
        transport,
        device_or_module,
        raise_on_error=raise_on_error,
        max_buffer_bytes=max_buffer_bytes,
    )
