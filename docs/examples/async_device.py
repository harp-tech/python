import asyncio

import numpy as np

from harp import serial
from harp.device import core
from harp.protocol import HarpMessage

SERIAL_PORT = "/dev/ttyUSB0"  # or "COMx" in Windows, where "x" is the serial port number


def print_timestamp(msg: HarpMessage[np.uint32]) -> None:
    print(f"[timestamp] {msg.timestamp:.6f}  {msg.payload}")


async def main() -> None:
    async with serial.open_device_async(port=SERIAL_PORT) as device:
        who_am_i = await device.read(core.WhoAmI)
        print(f"WhoAmI: {who_am_i.payload}")

        # A plain handler, as on the synchronous device.
        device.subscribe(core.TimestampSeconds, print_timestamp)

        # An async handler, which may await requests to the device.
        async def report_control(msg: HarpMessage) -> None:
            control = await device.read(core.OperationControl)
            print(f"[{msg.address}] operation control: {control.payload}")

        device.subscribe_all(report_control)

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
        await asyncio.sleep(5.0)  # listen for five seconds


asyncio.run(main())
