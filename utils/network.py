# import struct
# from enum import Enum
# from socket import socket
# from typing import Union
# import zlib
# import numpy as np

# from .constants import (
#     INT16_MAX,
#     LIPSYNC_FRAMES_FORMAT,  # np.uint8
#     MIC_AUDIO_FORMAT,  # np.int16
#     AudioType,
#     FramesType,
#     VideoType,
# )


# class MsgType(bytes, Enum):
#     READY = b"R"
#     END = b"E"
#     TURN_TOKEN = b"X"

#     TEXT = b"T"
#     AUDIO = b"A"
#     FRAMES = b"F"
#     VIDEO = b"V"


# PayloadType = Union[AudioType, FramesType, str, VideoType, bytes]


# def recv_exact(conn: socket, n: int) -> bytes:
#     parts = []
#     remaining = n
#     while remaining:
#         chunk = conn.recv(remaining)
#         if not chunk:
#             raise ConnectionResetError("Socket closed by peer")
#         parts.append(chunk)
#         remaining -= len(chunk)
#     return b"".join(parts)


# def deserialize_payload(msg_type: MsgType, payload: bytes) -> PayloadType:
#     if msg_type == MsgType.AUDIO:
#         # audio = np.frombuffer(payload, dtype=MIC_AUDIO_FORMAT)
#         return np.frombuffer(zlib.decompress(payload), dtype=MIC_AUDIO_FORMAT)

#     elif msg_type == MsgType.VIDEO:
#         audio_len, frames_len = struct.unpack("!II", payload[:8])
#         audio_buf = payload[8 : 8 + audio_len]
#         frames_buf = payload[8 + audio_len : 8 + audio_len + frames_len]
#         audio = np.frombuffer(audio_buf, dtype=MIC_AUDIO_FORMAT)
#         frames = np.frombuffer(frames_buf, dtype=LIPSYNC_FRAMES_FORMAT)
#         return audio, frames

#     elif msg_type == MsgType.TEXT:
#         return payload.decode("utf-8")

#     elif msg_type == MsgType.FRAMES:
#         return np.frombuffer(payload, dtype=LIPSYNC_FRAMES_FORMAT)

#     return payload


# def recv_message(conn: socket) -> tuple[MsgType, PayloadType]:
#     header = recv_exact(conn, 4)
#     msg_len = struct.unpack("!I", header)[0]
#     body = recv_exact(conn, msg_len)
#     msg_type = MsgType(body[:1])
#     payload = body[1:]
#     # print(f"received msg of type: {msg_type}")
#     return msg_type, deserialize_payload(msg_type, payload)


# def serialize_payload(msg_type: MsgType, payload: PayloadType) -> bytes:
#     if msg_type == MsgType.AUDIO:
#         assert isinstance(payload, np.ndarray)
#         if not np.issubdtype(payload.dtype, MIC_AUDIO_FORMAT):
#             payload = (payload * INT16_MAX).astype(MIC_AUDIO_FORMAT)
#         payload = zlib.compress(payload.tobytes())

#         return payload

#     elif msg_type == MsgType.VIDEO:
#         audio, frames = payload
#         assert isinstance(audio, np.ndarray)
#         assert isinstance(frames, np.ndarray)

#         if not np.issubdtype(audio.dtype, MIC_AUDIO_FORMAT):
#             audio = (audio * INT16_MAX).astype(MIC_AUDIO_FORMAT)

#         audio_bytes = audio.tobytes()
#         frame_bytes = frames.tobytes()

#         header = struct.pack("!II", len(audio_bytes), len(frame_bytes))
#         return header + audio_bytes + frame_bytes

#     elif msg_type == MsgType.TEXT:
#         assert isinstance(payload, str)
#         return payload.encode("utf-8")

#     elif msg_type == MsgType.FRAMES:
#         assert isinstance(payload, np.ndarray)
#         return payload.astype(LIPSYNC_FRAMES_FORMAT).tobytes()

#     return bytes(payload)  # type: ignore


# def send_message(conn: socket, msg_type: MsgType, payload: PayloadType) -> None:
#     payload_bytes = serialize_payload(msg_type, payload)
#     data = msg_type + payload_bytes
#     # print(f"Sending {len(data)} bytes of type: {msg_type}")
#     conn.sendall(struct.pack("!I", len(data)) + data)

import struct
import zlib
from enum import Enum
from socket import socket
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


def recv_exact(conn: socket, n: int) -> bytearray:
    buf = bytearray(n)
    mv = memoryview(buf)
    while n:
        r = conn.recv_into(mv, n)
        if r == 0:
            raise ConnectionResetError("socket closed by peer")
        mv = mv[r:]
        n -= r
    return buf


@CodecRegistry.codec(MsgType.AUDIO)
def serialize_audio(arr: np.ndarray) -> bytes:
    if not np.issubdtype(arr.dtype, MIC_AUDIO_FORMAT):
        arr = (arr * INT16_MAX).astype(MIC_AUDIO_FORMAT)
    return zlib.compress(arr.tobytes(), level=5)


@CodecRegistry.codec(MsgType.AUDIO)
def deserialize_audio(buf: memoryview) -> AudioType:
    decompressed = zlib.decompress(buf.tobytes())
    return np.frombuffer(decompressed, dtype=MIC_AUDIO_FORMAT)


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
def serialize_video(
    tup: Tuple[np.ndarray, Union[np.ndarray, bytes, memoryview]],
) -> bytes:
    audio, frame = tup
    a_b = serialize_audio(audio)
    f_b = serialize_frame(frame)
    return _pack_II(len(a_b), len(f_b)) + a_b + f_b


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


def recv_message(conn: socket) -> tuple[MsgType, PayloadType]:
    header = recv_exact(conn, 4)
    msg_len = _unpack_I(header, 0)[0]
    body = recv_exact(conn, msg_len)
    msg_type = MsgType(bytes([body[0]]))
    payload = memoryview(body)[1:]
    return msg_type, deserialize_payload(msg_type, payload)


def send_message(conn: socket, msg_type: MsgType, payload: PayloadType) -> None:
    assert isinstance(msg_type, MsgType), f"got {msg_type} type: {payload}"
    payload_bytes = serialize_payload(msg_type, payload)
    data = msg_type.value + payload_bytes
    conn.sendall(_pack_I(len(data)) + data)


def forward_raw(conn_in: socket, conn_out: socket) -> bool:
    """
    Forwards one complete length-prefixed packet from conn_in to conn_out.
    Returns False if the connection was closed cleanly or broken.
    """
    try:
        header = recv_exact(conn_in, 4)
        msg_len = _unpack_I(header, 0)[0]
        body = recv_exact(conn_in, msg_len)
        conn_out.sendall(header)
        conn_out.sendall(body)
    except ConnectionResetError:
        raise
    except (OSError, BrokenPipeError):
        raise ConnectionResetError("Socket error")
