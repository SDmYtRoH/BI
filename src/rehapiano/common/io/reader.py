"""Decode raw RehaPiano ``results_*`` files.

File layers: JSON -> ``payload.raw`` (Base64) -> zlib -> pickle (a list of
attempts, each a list of 72-byte packets). A packet is a little-endian
``uint64`` millisecond timestamp followed by 16 ``float32`` channels; only the
ten channels in ``config.SOURCE_CHANNELS`` carry finger forces.

No cleaning happens here: the output is the raw ~1000 Hz stream, NaNs included.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import struct
import zlib
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

from rehapiano.common.config import CHANNELS_PER_PACKET, SOURCE_CHANNELS

PathLike = Union[str, Path]
RawAttempt = Tuple[np.ndarray, np.ndarray]  # (timestamps_ms, sensor_values[n, 10])

PACKET_DTYPE = np.dtype([("timestamp_ms", "<u8"), ("channels", "<f4", (CHANNELS_PER_PACKET,))])


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickle built-in data containers without importing arbitrary classes."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("Class loading is disabled")

    def persistent_load(self, persistent_id):
        raise pickle.UnpicklingError("Persistent objects are disabled")


def read_raw_attempts(path: PathLike) -> List[RawAttempt]:
    """Return ``(timestamps_ms, sensor_values)`` for every attempt in the file.

    ``sensor_values`` has one column per entry of ``config.SENSOR_COLUMNS``.
    Accepts a ``results_*`` file or a ``steps/*.pkl`` file of the curated export (same data).
    Raises ``ValueError`` for a structurally broken file.
    """

    if Path(path).suffix == ".pkl":
        return read_export_attempts(path)
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        encoded_raw = document["payload"]["raw"]
    except (KeyError, TypeError) as error:
        raise ValueError("The file does not contain payload.raw") from error

    packed = zlib.decompress(base64.b64decode(encoded_raw, validate=True))
    attempts = _DataOnlyUnpickler(io.BytesIO(packed)).load()
    if not isinstance(attempts, (list, tuple)):
        raise ValueError("Expected a sequence of measurement attempts")

    decoded: List[RawAttempt] = []
    for attempt_number, attempt in enumerate(attempts, start=1):
        if not isinstance(attempt, (list, tuple)):
            raise ValueError(f"Attempt {attempt_number} is not a packet sequence")
        packets = [packet for packet in attempt if packet is not None]
        if not packets:
            raise ValueError(f"Attempt {attempt_number} contains no data packets")
        if any(not isinstance(packet, (bytes, bytearray)) or len(packet) != PACKET_DTYPE.itemsize
               for packet in packets):
            raise ValueError(f"Attempt {attempt_number} contains an invalid packet")

        packet_array = np.frombuffer(b"".join(packets), dtype=PACKET_DTYPE)
        timestamps_ms = packet_array["timestamp_ms"].astype(np.int64)
        sensor_values = packet_array["channels"][:, SOURCE_CHANNELS].astype(np.float64)
        decoded.append((timestamps_ms, sensor_values))
    return decoded


def _float_bits_to_ms(value: float) -> int:
    """The export stores the uint64 millisecond timestamp in the 8 bytes of a float."""

    return struct.unpack("<q", struct.pack("<d", value))[0]


def read_export_attempts(path: PathLike) -> List[RawAttempt]:
    """Attempts of a ``steps/<measurement_id>_<step_id>.pkl`` file of the export ``final_pre_studentov_*``.

    The file is a pickled list of attempts; an attempt is a list of ``(t, values)`` samples, ``values`` are
    the 16 channels and ``t`` is the timestamp whose float bytes hold an int64 (ms since 1970). The result
    is identical to :func:`read_raw_attempts` on the matching ``results_*`` file.
    """

    with open(path, "rb") as handle:
        attempts = _DataOnlyUnpickler(handle).load()
    if not isinstance(attempts, (list, tuple)):
        raise ValueError("Expected a sequence of measurement attempts")

    decoded: List[RawAttempt] = []
    for attempt_number, attempt in enumerate(attempts, start=1):
        samples = [sample for sample in attempt if sample is not None]
        if not samples:
            raise ValueError(f"Attempt {attempt_number} contains no samples")
        try:
            timestamps_ms = np.array([_float_bits_to_ms(sample[0]) for sample in samples], dtype=np.int64)
            channels = np.asarray([sample[1] for sample in samples], dtype=np.float64)
        except (TypeError, IndexError, struct.error) as error:
            raise ValueError(f"Attempt {attempt_number} contains an invalid sample") from error
        if channels.ndim != 2 or channels.shape[1] != CHANNELS_PER_PACKET:
            raise ValueError(f"Attempt {attempt_number}: expected {CHANNELS_PER_PACKET} channels per sample")
        # float32 like the packets of results_* files
        decoded.append((timestamps_ms, channels[:, SOURCE_CHANNELS].astype(np.float32).astype(np.float64)))
    return decoded
