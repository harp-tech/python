# Use a device from asyncio

This example demonstrates the asynchronous client, for applications built on `asyncio`. `serial.open_device_async` takes the same arguments as `serial.open_device`, including a device module, and returns an `AsyncDevice` with the same methods as `Device`:

- `await device.read(register)` and `await device.write(register, value)` wait for the reply without blocking the event loop.
- `device.subscribe(register, handler)` and `device.subscribe_all(handler)` register handlers for the messages the device sends, and return a `Subscription`, exactly as on the synchronous device. A handler can be a plain function or an `async` one, which may itself await `read()` or `write()`.

As on the synchronous device, handlers run one message at a time, in subscription order, on a task of their own. A plain handler that blocks, for example on file I/O, blocks the whole event loop, so run blocking work with `asyncio.to_thread`.

The device opens when entering `async with`, or when awaited (`device = await serial.open_device_async(...)`, closed later with `await device.close()`).

Messages wait in a queue until the handlers have been called with them, without bound by default. Pass `max_buffer_bytes` to the factory to drop the oldest messages once the handlers fall behind; drops are counted in `device.dropped_messages`.

To add methods of your own, subclass `AsyncDevice` with `async` methods and pass the subclass to `open_device_async`. A subclass of the synchronous `Device` cannot be used, since its methods block.

{% include-markdown "includes/serial-port.md" %}

<!--codeinclude-->
```python
[](./async_device.py)
```
<!--/codeinclude-->
