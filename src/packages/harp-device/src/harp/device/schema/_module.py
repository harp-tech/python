"""Emit a Python module of register classes from a device schema.

A generated device package is already a module, with register classes at module level
and a ``REGISTER_MAP`` beside them. :func:`create_device_module` builds the same
structure at runtime from a ``device.yml``, so either is accessed the same way, by name
from the module or by address through ``REGISTER_MAP``.
"""

import codecs
import types
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from harp.protocol import RegisterBase

from harp.device.core import REGISTER_MAP as CORE_REGISTER_MAP
from ._emit import ConverterValue, _Emitter, parse_device_schema

_DEFAULT_NAME = "Device"
"""Module name used when the schema carries no ``device`` header."""

DEVICE_SCHEMA_FILENAME = "device.yml"
"""Conventional name of the schema file, inside a device repository or a recording."""


@runtime_checkable
class DeviceModule(Protocol):
    """Any module that describes a device, however it was produced.

    A generated device package and :class:`RuntimeDeviceModule` both match. The core
    register set does not, since it carries registers but describes no device.
    :class:`SchemaDeviceModule` also requires the schema.
    """

    DEVICE_NAME: str
    """The device name, which prefixes the files of its recordings."""

    WHO_AM_I: int
    """The device identity class, or zero for an unregistered device."""

    REGISTER_MAP: dict[int, type[RegisterBase[Any]]]
    """The register class at each address, for both the core and application registers."""


@runtime_checkable
class SchemaDeviceModule(DeviceModule, Protocol):
    """A device module that also carries its own device schema.

    A generated device package and :class:`RuntimeDeviceModule` both match. Declare it
    wherever the schema is needed::

        def save_schema(module: SchemaDeviceModule, path: Path) -> None:
            path.write_text(module.DEVICE_METADATA, newline="\\n")
    """

    DEVICE_METADATA: str
    """The contents of the metadata file that describes the device registers."""


class RuntimeDeviceModule(types.ModuleType):
    """The type of the module returned by :func:`create_device_module`.

    The declarations of the schema are accessed by name and typed ``Any``, since they
    exist only at runtime. ``DEVICE_NAME``, ``DEVICE_METADATA``, ``REGISTER_MAP``,
    ``WHO_AM_I``, and ``__all__`` are declared here and carry their own types.
    """

    DEVICE_NAME: str
    """The device name declared by the schema. Empty when absent."""

    WHO_AM_I: int
    """The device identity class declared by the schema. Zero when absent."""

    DEVICE_METADATA: str
    """The contents of the metadata file that describes the device registers."""

    REGISTER_MAP: dict[int, type[RegisterBase[Any]]]
    """The register class at each address, with the core Harp registers merged with
    those of the schema."""

    __all__: list[str]
    """The declarations of the schema, beside ``DEVICE_NAME``, ``DEVICE_METADATA``,
    ``REGISTER_MAP``, and ``WHO_AM_I``."""


def create_device_module(
    text: str | bytes,
    *,
    name: Optional[str] = None,
    converters: Optional[Mapping[str, ConverterValue]] = None,
    require_converters: bool = True,
) -> RuntimeDeviceModule:
    """Emit a module of register classes from ``device.yml`` text.

    The module declares the registers of the schema beside the enums and payload
    classes they are built from, so ``behavior.AnalogData``,
    ``behavior.AnalogDataPayload``, and ``behavior.EncoderModeMask`` all resolve. The
    core registers are accessed through ``REGISTER_MAP`` and imported by name from
    :mod:`harp.device.core`. Each declaration resolves as ``Any``. Beside them it
    carries:

    * ``REGISTER_MAP``, the device address space, core registers included, where a
      device register replaces the core one on an address clash;
    * ``WHO_AM_I``, the identity class declared by the schema, or zero for an
      unregistered device;
    * ``DEVICE_METADATA``, the schema text with line endings normalized to line feeds;
    * ``DEVICE_NAME``, the ``device`` name of the schema, or ``name`` when specified,
      and empty for a header-less register fragment;
    * ``__name__``, the same name, or a default name when it is empty;
    * ``__doc__``, the optional ``description`` of the schema.

    ``text`` is the schema itself rather than a path to it, so read the file first. A
    name that describes two declarations raises. The module is **not** registered in
    :data:`sys.modules`, so bind the result::

        behavior = create_device_module(Path("device.yml").read_bytes())
        behavior.AnalogData
    """
    schema_text = _metadata_text(text)
    device = parse_device_schema(schema_text)
    emitter = _Emitter(device, converters, require_converters)
    registers = emitter.emit()
    device_name = name or device.device or ""
    module_name = device_name or _DEFAULT_NAME

    contents: dict[str, Any] = {**emitter.enums, **emitter.payloads, **registers}
    register_map = {cls.address: cls for cls in CORE_REGISTER_MAP.values()}
    register_map.update({cls.address: cls for cls in registers.values()})

    for declaration in contents.values():
        declaration.__module__ = module_name

    module = RuntimeDeviceModule(module_name, device.description)
    vars(module).update(
        contents,
        DEVICE_NAME=device_name,
        DEVICE_METADATA=schema_text,
        REGISTER_MAP=register_map,
        WHO_AM_I=int(device.whoAmI or 0),
        __all__=[*sorted(contents), "DEVICE_NAME", "DEVICE_METADATA", "REGISTER_MAP", "WHO_AM_I"],
    )
    return module


def _metadata_text(text: str | bytes) -> str:
    """The schema as a string, with line endings normalized to line feeds.

    A byte string is decoded by its byte order mark where it carries one, and as UTF-8 otherwise.
    """
    if isinstance(text, bytes):
        bom_utf16 = text.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        text = text.decode("utf-16" if bom_utf16 else "utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")
