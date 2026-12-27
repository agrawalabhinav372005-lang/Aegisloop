import io
import struct
import zipfile
import zlib

import numpy as np
import pytest

from aegisloop import complementarity as phase
from aegisloop import npz_rows
from aegisloop.model_ready import load_partition


@pytest.mark.parametrize("invalid", [True, False, 17192.0, np.int64(17192), np.float64(17192), None, "17192"])
@pytest.mark.parametrize("side", [0, 1])
def test_invalid_boundary_types_rejected_before_opening(monkeypatch, invalid, side):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid input reached the archive")
    monkeypatch.setattr(zipfile, "ZipFile", forbidden)
    bounds = [17192, 19573]
    bounds[side] = invalid
    with pytest.raises(ValueError, match="integer row boundaries"):
        phase.bounded(None, "y_raw", *bounds)


def test_premature_deflate_end_inside_requested_rows(tmp_path):
    """An intact compressed stream can end before its advertised NPY payload."""
    stream = io.BytesIO()
    np.save(stream, np.arange(10, dtype=np.float64))
    payload = stream.getvalue()
    path = tmp_path / "short.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("x.npy", payload[:-16])
    raw = bytearray(path.read_bytes())
    central = raw.index(b"PK\x01\x02")
    struct.pack_into("<I", raw, central + 24, len(payload))
    path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive:
        np.testing.assert_array_equal(npz_rows.read_rows(archive, "x", 0, 8), np.arange(8))
        with pytest.raises(ValueError, match="Premature DEFLATE"):
            npz_rows.read_rows(archive, "x", 0, 9)


def test_malformed_deflate_is_a_value_error(tmp_path):
    path = tmp_path / "malformed.npz"
    np.savez_compressed(path, x=np.arange(10))
    raw = bytearray(path.read_bytes())
    name_size, extra_size = struct.unpack_from("<HH", raw, 26)
    raw[30 + name_size + extra_size] = 0xff
    path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive, pytest.raises(ValueError, match="Invalid DEFLATE"):
        npz_rows.read_rows(archive, "x", 0, 1)


@pytest.mark.parametrize("start,stop", [(17192, 19573), (19573, 20625)])
@pytest.mark.parametrize("compressed", [False, True])
def test_decoder_never_emits_protected_bytes(tmp_path, monkeypatch, start, stop, compressed):
    """Observe actual inflater output or stored reads, including NPY headers."""
    values = np.arange(20628 * 7, dtype=np.float64).reshape(-1, 7)
    values[stop:] = np.nan
    path = tmp_path / "fixture.npz"
    (np.savez_compressed if compressed else np.savez)(path, values=values)
    header = io.BytesIO()
    np.save(header, values)
    limit = header.tell() - values.nbytes + stop * values.strides[0]
    emitted = 0

    def observe(data):
        nonlocal emitted
        emitted += len(data)
        assert emitted <= limit
        return data

    original_decoder = zlib.decompressobj

    class Decoder:
        def __init__(self, *args):
            self.inner = original_decoder(*args)

        @property
        def unconsumed_tail(self):
            return self.inner.unconsumed_tail

        @property
        def eof(self):
            return self.inner.eof

        def decompress(self, data, max_length):
            assert 0 < max_length <= limit - emitted
            return observe(self.inner.decompress(data, max_length))

    with zipfile.ZipFile(path) as archive:
        if compressed:
            monkeypatch.setattr(npz_rows.zlib, "decompressobj", Decoder)
        else:
            original = archive.fp.read
            archive.fp.seek(archive.getinfo("values.npy").header_offset + 26)
            offset = archive.fp.tell() + 4 + sum(int.from_bytes(original(2), "little") for _ in range(2))
            def guarded(size):
                position = archive.fp.tell()
                data = original(size)
                return observe(data) if position >= offset else data
            monkeypatch.setattr(archive.fp, "read", guarded)
        result = npz_rows.read_rows(archive, "values", start, stop)
    assert emitted == limit
    np.testing.assert_array_equal(result, values[start:stop])


@pytest.mark.parametrize("key,start,stop", [
    ("y_raw", 17192, 19574), ("y_normalized", 19573, 20625),
    ("X_raw", 17192, 20626), ("gate_features", 20625, 20626),
])
def test_unapproved_range_rejected_before_opening(tmp_path, key, start, stop):
    with pytest.raises(ValueError):
        phase.bounded(tmp_path / "absent.npz", key, start, stop)


@pytest.mark.parametrize("part", ["gate_development", "development_validation", "controller_training",
                                  "policy_validation", "final_test"])
def test_general_loader_cannot_bypass_restricted_path(tmp_path, part):
    with pytest.raises(KeyError):
        load_partition(tmp_path, "MT_313", part)


def test_unknown_gate_client_rejected():
    with pytest.raises(ValueError, match="client"):
        phase.load_development_fit("MT_000")
