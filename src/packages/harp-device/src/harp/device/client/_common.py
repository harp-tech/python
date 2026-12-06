"""Protocol logic shared by the synchronous and the asynchronous device clients."""

from collections.abc import Iterable

from harp.protocol import HarpMessage, MessageType

from harp.device.schema import DeviceModuleLike

MessageTypeFilter = MessageType | Iterable[MessageType]
"""Message types a subscription reacts to, as a single type or an iterable."""


class DeviceError(Exception):
    """Raised when the device replies to a request with the error flag set.

    The reply is kept as :attr:`reply`, so the frame sent by the device stays available
    for inspection. Construct the device with ``raise_on_error=False`` to receive such
    a reply as an ordinary return value instead.
    """

    def __init__(self, reply: HarpMessage) -> None:
        super().__init__(
            f"Device returned error for register address {reply.address} "
            f"(0x{reply.address:02x}). Payload: {reply.payload_bytes.hex()}"
        )
        self.reply = reply
        """The error reply, as received."""


def normalize_message_types(message_types: MessageTypeFilter) -> frozenset[MessageType]:
    if isinstance(message_types, MessageType):
        return frozenset({message_types})
    return frozenset(message_types)


def expected_who_am_i(device_module: DeviceModuleLike | None) -> int | None:
    """The ``WhoAmI`` to validate on open, or ``None`` when the check is skipped."""
    if device_module is None or device_module.WHO_AM_I == 0x0:
        return None
    return device_module.WHO_AM_I


def check_who_am_i(device_module: DeviceModuleLike, actual: int) -> None:
    expected = device_module.WHO_AM_I
    if actual != expected:
        raise RuntimeError(
            f"WhoAmI mismatch: {device_module.DEVICE_NAME} expects 0x{expected:04x} "
            f"but the device reported 0x{actual:04x}."
        )
