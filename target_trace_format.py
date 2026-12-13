from __future__ import annotations

import ctypes
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO

from memory.player_struct import OsuObjectData, RewardEvent, SharedObservation

MAGIC = b"OSUTRACE"
VERSION = 1
HEADER = struct.Struct("<8sII")
RECORD_METADATA = struct.Struct("<qIqid")
PLAYER_DATA_SIZE = (
    ctypes.sizeof(SharedObservation)
    + ctypes.sizeof(OsuObjectData) * 10
    + ctypes.sizeof(RewardEvent) * 10
)
RECORD_SIZE = RECORD_METADATA.size + PLAYER_DATA_SIZE


@dataclass(frozen=True, slots=True)
class TraceRecord:
    frame_id: int
    episode: int
    target_object_id: int
    target_type: int
    last_distance: float
    player_data: bytes


def write_header(file: BinaryIO) -> None:
    file.write(HEADER.pack(MAGIC, VERSION, PLAYER_DATA_SIZE))


def read_header(file: BinaryIO) -> None:
    raw_header = file.read(HEADER.size)
    if len(raw_header) != HEADER.size:
        raise ValueError("Trace file is missing its complete header.")

    magic, version, player_data_size = HEADER.unpack(raw_header)
    if magic != MAGIC:
        raise ValueError("Not an osu! target trace file.")
    if version != VERSION:
        raise ValueError(f"Unsupported trace version: {version}.")
    if player_data_size != PLAYER_DATA_SIZE:
        raise ValueError("Trace player-data layout does not match this version.")


def iter_records(file: BinaryIO) -> Iterator[TraceRecord]:
    while raw_record := file.read(RECORD_SIZE):
        if len(raw_record) != RECORD_SIZE:
            raise ValueError("Trace file ends with an incomplete frame record.")

        metadata = RECORD_METADATA.unpack_from(raw_record)
        yield TraceRecord(
            metadata[0],
            metadata[1],
            metadata[2],
            metadata[3],
            metadata[4],
            raw_record[RECORD_METADATA.size :],
        )


def read_record_at(file: BinaryIO, index: int) -> TraceRecord:
    if index < 0:
        raise IndexError("Frame index cannot be negative.")

    file.seek(HEADER.size + index * RECORD_SIZE)
    raw_record = file.read(RECORD_SIZE)
    if len(raw_record) != RECORD_SIZE:
        raise IndexError(f"Frame index {index} is outside the trace file.")

    metadata = RECORD_METADATA.unpack_from(raw_record)
    return TraceRecord(
        metadata[0],
        metadata[1],
        metadata[2],
        metadata[3],
        metadata[4],
        raw_record[RECORD_METADATA.size :],
    )
