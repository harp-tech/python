# Use a device from asyncio

This example demonstrates the asynchronous client, for applications built on `asyncio`. `serial.open_device_async` takes the same arguments as `serial.open_device`, including a device module, and returns an `AsyncDevice`:

- `await device.read(register)` and `await device.write(register, value)` wait for the reply without blocking the event loop.
- `device.events(register)` is a stream of the messages the device sends for one register, typed by its payload, consumed with `async for`. `device.messages()` streams the raw messages of every register.

Like a subscription to a device in Bonsai, every stream receives every matching message, from the moment it is created, independently of other streams. The device opens when entering `async with`, or when awaited (`device = await serial.open_device_async(...)`, closed later with `await device.close()`).

Streams buffer messages until they are consumed, without bound by default. Pass `max_buffer_bytes` to the factory, or to a single `events()` call, to drop the oldest messages of a stream that falls behind; each stream counts its drops in `stream.dropped`.

To add methods of your own, subclass `AsyncDevice` with `async` methods and pass the subclass to `open_device_async`. A subclass of the synchronous `Device` cannot be used, since its methods block.

{% include-markdown "includes/serial-port.md" %}

<!--codeinclude-->
```python
[](./async_device.py)
```
<!--/codeinclude-->
