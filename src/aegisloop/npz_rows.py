"""Read C-order NPY rows without ZIP decompression beyond the requested end."""

import struct
import zipfile
import zlib

import numpy as np


class _Member:
    """Bound decoded bytes, including header reads. ZIP metadata is read separately."""

    def __init__(self, archive: zipfile.ZipFile, name: str):
        info = archive.getinfo(name)
        if (info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or sum(i.filename == name for i in archive.infolist()) != 1):
            raise ValueError("Unsupported or ambiguous NPZ member")
        self.file = archive.fp
        self.file.seek(info.header_offset)
        # ZIP local file header, followed by the name and variable-length extra fields.
        header = self.file.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid NPZ local header")
        method = struct.unpack_from("<H", header, 8)[0]
        name_size, extra_size = struct.unpack_from("<HH", header, 26)
        if method != info.compress_type or self.file.read(name_size) != name.encode("ascii"):
            raise ValueError("NPZ header mismatch")
        self.file.seek(extra_size, 1)
        self.remaining = info.compress_size
        self.size = info.file_size
        self.decoder = zlib.decompressobj(-zlib.MAX_WBITS) if method == zipfile.ZIP_DEFLATED else None
        self.pending = b""
        self.position = 0

    def read(self, count: int) -> bytes:
        if count < 0 or self.position + count > self.size:
            raise ValueError("Invalid member byte count")
        data = bytearray()
        while len(data) < count:
            needed = count - len(data)
            if not self.pending:
                size = min(self.remaining, 65536 if self.decoder else needed)
                self.pending = self.file.read(size)
                self.remaining -= len(self.pending)
                if not self.pending:
                    raise ValueError("Truncated NPZ member")
            if self.decoder:
                try:
                    decoded = self.decoder.decompress(self.pending, max_length=needed)
                except zlib.error as exc:
                    raise ValueError("Invalid DEFLATE stream") from exc
                if not decoded and self.decoder.unconsumed_tail == self.pending:
                    raise ValueError("DEFLATE decoder made no progress")
                data.extend(decoded)
                self.pending = self.decoder.unconsumed_tail
                if self.decoder.eof and len(data) < count:
                    raise ValueError("Premature DEFLATE end of stream")
            else:
                data.extend(self.pending)
                self.pending = b""
        self.position += count
        return bytes(data)


def read_rows(archive: zipfile.ZipFile, key: str, start: int, stop: int) -> np.ndarray:
    """Decode only through the exclusive stop. Callers verify the archive hash first."""
    stream = _Member(archive, key + ".npy")
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Expected NPY version 1")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if (fortran or dtype.hasobject or not shape or type(start) is not int or type(stop) is not int
            or not 0 <= start < stop <= shape[0]):
        raise ValueError("Invalid NPY row layout or boundaries")
    row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
    if row_bytes <= 0 or stream.position + row_bytes * shape[0] != stream.size:
        raise ValueError("NPY payload length mismatch")
    # A deflate stream must traverse the prefix. Discard it without constructing an array.
    skip = start * row_bytes
    while skip:
        chunk = min(skip, 65536)
        stream.read(chunk)
        skip -= chunk
    data = stream.read((stop - start) * row_bytes)
    return np.frombuffer(data, dtype=dtype).reshape((stop - start, *shape[1:]))
