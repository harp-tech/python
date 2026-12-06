import asyncio

from harp import serial
from harp.device import core

SERIAL_PORT = "/dev/ttyUSB0"  # or "COMx" in Windows, where "x" is the serial port number


async def print_timestamps(device, seconds: float) -> None:
    # Each stream receives every matching message, independently of other streams.
    async with asyncio.timeout(seconds):
        async for msg in device.events(core.TimestampSeconds):
            print(f"[timestamp] {msg.timestamp:.6f}  {msg.payload}")


async def main() -> None:
    async with serial.open_device_async(port=SERIAL_PORT) as device:
        who_am_i = await device.read(core.WhoAmI)
        print(f"WhoAmI: {who_am_i.payload}")

        # Start listening before enabling the heartbeat, so no event is missed.
        listener = asyncio.create_task(print_timestamps(device, seconds=5.0))
        await device.write(
            core.OperationControl,
            core.OperationControlPayload(
                operation_mode=core.OperationMode.ACTIVE,
                dump_registers=False,
                heartbeat=core.EnableFlag.ENABLED,
                mute_replies=False,
                operation_led=core.EnableFlag.ENABLED,
                visual_indicators=core.EnableFlag.ENABLED,
            ),
        )
        try:
            await listener
        except TimeoutError:
            pass  # stopped listening after five seconds


asyncio.run(main())
