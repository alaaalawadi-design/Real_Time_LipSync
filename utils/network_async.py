import asyncio
import struct

from enum import Enum
from io import BytesIO

# from time import perf_counter
from typing import Callable, Tuple, Union

import numpy as np

from .constants import (
    INT16_MAX,
    LIPSYNC_FRAMES_FORMAT,
    MIC_AUDIO_FORMAT,
    AudioType,
    FramesType,
    VideoType,
)
from .logger import get_logger

logger = get_logger(__name__)

_pack_I = struct.Struct("!I").pack
_unpack_I = struct.Struct("!I").unpack_from
_pack_II = struct.Struct("!II").pack
_unpack_II = struct.Struct("!II").unpack_from


class MsgType(bytes, Enum):
    READY = b"R"
    END = b"E"
    TURN_TOKEN = b"X"
    TEXT = b"T"
    AUDIO = b"A"
    FRAMES = b"F"
    VIDEO = b"V"


PayloadType = Union[AudioType, FramesType, str, VideoType, bytes]


class CodecRegistry:
    serialize_map: dict[bytes, Callable] = {}
    deserialize_map: dict[bytes, Callable] = {}

    @classmethod
    def codec(cls, msg_type: MsgType):
        def decorator(fn: Callable):
            name = fn.__name__
            if name.startswith("serialize_"):
                cls.serialize_map[msg_type.value] = fn
            elif name.startswith("deserialize_"):
                cls.deserialize_map[msg_type.value] = fn
            else:
                raise ValueError("Codec function name must start with serialize_ or deserialize_")
            return fn

        return decorator


async def recv_exact(reader: asyncio.StreamReader, n: int) -> bytes:
    """Reads exactly `n` bytes from the `StreamReader` using the built-in optimized readexactly method"""
    return await reader.readexactly(n)


async def recv_message(reader):
    # t0 = perf_counter()
    header = await recv_exact(reader, 4)
    msg_len = _unpack_I(header, 0)[0]
    body = await recv_exact(reader, msg_len)
    msg_type = MsgType(bytes([body[0]]))
    payload = memoryview(body)[1:]
    # logger.debug(f"recv_message[{msg_type}]: {(perf_counter() - t0) * 1000:.2f} ms, size={msg_len}")
    return msg_type, deserialize_payload(msg_type, payload)


async def send_message(writer, msg_type, payload):
    # t0 = perf_counter()
    payload_bytes = serialize_payload(msg_type, payload)
    data = msg_type.value + payload_bytes
    writer.write(_pack_I(len(data)) + data)
    await writer.drain()
    # logger.debug(f"send_message[{msg_type}]: {(perf_counter() - t0) * 1000:.2f} ms, size={len(data)} bytes")


async def forward_raw(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    """
    Forwards one complete length-prefixed packet from reader to writer.
    Raises ConnectionResetError if the connection was closed or broken.
    """
    # Read 4-byte length prefix
    header = await recv_exact(reader, 4)
    msg_len = _unpack_I(header, 0)[0]

    # Read the message body
    body = await recv_exact(reader, msg_len)

    # Write header and body to the destination
    writer.write(header)
    writer.write(body)
    await writer.drain()


@CodecRegistry.codec(MsgType.AUDIO)
def serialize_audio(arr: AudioType) -> bytes:
    if arr.dtype != MIC_AUDIO_FORMAT:
        # logger.warning(f"Expected {MIC_AUDIO_FORMAT} audio format, got {arr.dtype}, converting")
        np.clip(arr, -1.0, 1.0, out=arr)
        arr = (arr * INT16_MAX).astype(MIC_AUDIO_FORMAT, copy=False)

    return arr.tobytes()


@CodecRegistry.codec(MsgType.AUDIO)
def deserialize_audio(buf: memoryview) -> AudioType:
    return np.frombuffer(buf, dtype=MIC_AUDIO_FORMAT)


@CodecRegistry.codec(MsgType.FRAMES)
def serialize_frame(buf: Union[bytes, memoryview]) -> bytes:
    return bytes(buf)


@CodecRegistry.codec(MsgType.FRAMES)
def deserialize_frame(buf: memoryview) -> FramesType:
    return np.frombuffer(buf, dtype=LIPSYNC_FRAMES_FORMAT)


@CodecRegistry.codec(MsgType.TEXT)
def serialize_text(s: str) -> bytes:
    return s.encode("utf-8")


@CodecRegistry.codec(MsgType.TEXT)
def deserialize_text(buf: memoryview) -> str:
    return buf.tobytes().decode("utf-8")


@CodecRegistry.codec(MsgType.VIDEO)
def serialize_video(tup: VideoType) -> bytes:
    a_b = serialize_audio(tup[0])
    f_b = serialize_frame(tup[1])
    out = BytesIO()
    out.write(_pack_II(len(a_b), len(f_b)))
    out.write(a_b)
    out.write(f_b)
    return out.getvalue()


@CodecRegistry.codec(MsgType.VIDEO)
def deserialize_video(buf: memoryview) -> Tuple[AudioType, FramesType]:
    audio_len, frames_len = _unpack_II(buf, 0)
    off = 8
    a_mv = buf[off : off + audio_len]
    f_mv = buf[off + audio_len : off + audio_len + frames_len]
    audio = deserialize_audio(a_mv)
    frames = deserialize_frame(f_mv)
    return audio, frames


def serialize_payload(msg_type: MsgType, payload: PayloadType) -> bytes:
    fn = CodecRegistry.serialize_map.get(msg_type.value, bytes)
    return fn(payload)


def deserialize_payload(msg_type: MsgType, payload_buf: memoryview) -> PayloadType:
    fn = CodecRegistry.deserialize_map.get(msg_type.value, bytes)
    return fn(payload_buf)
