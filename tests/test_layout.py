"""Optional balanced selection and independently coded plane groups."""
import struct
import zlib

import numpy as np
import pytest

import neve
from neve import array, backend, safe


@pytest.mark.parametrize("mode", ["group2", "group4", "group8", "split2", "split4", "split8"])
@pytest.mark.parametrize("planes", [1, 8, 11])
@pytest.mark.parametrize("mapped", [False, True])
def test_group_roundtrip(mode, planes, mapped):
    x = np.random.default_rng(239).normal(size=(planes, 11, 23)).astype("f")[:, ::-1]
    x[0, 0, :3] = np.nan, -np.inf, np.inf
    limits = np.full(x.shape, .1)
    if mapped:
        limits[::2, 4:7] = .01
        limits[-1, -1] = .005
    n = int(mode[-1])
    depth = n if mode.startswith("group") else (planes+n-1)//n
    opts = dict(eb=.1, layout=mode, ebmap=limits if mapped else None)
    blob = neve.compress_array(x, encoder="numba", **opts)
    info = neve.array_info(blob)
    assert info == dict(shape=x.shape, layout=mode, blobs=(planes+depth-1)//depth)
    y = neve.decompress_array(blob, backend="numba")
    valid = np.isfinite(x)
    np.testing.assert_array_equal(y[~valid], x[~valid])
    assert np.all(np.abs(x[valid].astype(float)-y[valid]) <= limits[valid])
    for i in range(planes):
        np.testing.assert_array_equal(neve.decompress_array(blob, backend="numba", index=i-planes), y[i])
    if not backend.rust_encoder_problem() and (not mapped or getattr(backend.neve_rs(), "HAS_VOXEL_BOUNDS", False)):
        assert blob == neve.compress_array(x, encoder="rust", threads=4, **opts)
        assert neve.decompress_array(blob, backend="rust", threads=4).tobytes() == y.tobytes()
        for i in (0, planes//2, -1):
            assert neve.decompress_array(blob, backend="rust", threads=4, index=i).tobytes() == y[i].tobytes()


def test_group_reads_one_blob(monkeypatch):
    x = np.arange(9*3*7, dtype="f").reshape(9, 3, 7)
    b = neve.compress_array(x, .1, layout="group4")
    original = safe.decompress
    seen = []

    def record(blob):
        out = original(blob)
        seen.append(out.shape[0])
        return out

    monkeypatch.setattr(safe, "decompress", record)
    for i in (3, -5, 8):
        y = neve.decompress_array(b, index=i, backend="numba")
        assert np.max(np.abs(y-x[i])) <= .1
    assert seen == [4, 4, 1]
    with pytest.raises(IndexError):
        neve.decompress_array(b, index=-10)


@pytest.mark.parametrize("mode,code", [("split2", 5), ("split4", 6), ("split8", 7)])
def test_split_layout_codes(mode, code):
    x = np.ones((11, 3, 7), dtype="f")
    blob = neve.compress_array(x, .1, layout=mode)
    assert blob[5] == code
    with pytest.raises(ValueError, match="3-D"):
        neve.compress_array(x[0], .1, layout=mode)
    with pytest.raises(ValueError, match="3-D"):
        neve.array_info(array._pack(2, (1, 3, 7), mode, [safe.compress(x[:1], .1)]))
    with pytest.raises(ValueError):
        neve.array_info(array._pack(3, x.shape, mode, [safe.compress(x, .1)]))


def test_invalid_group_shape_and_index():
    x = np.ones((9, 3, 7), dtype="f")
    with pytest.raises(ValueError):
        neve.compress_array(x[0], .1, layout="group4")
    frames = [safe.compress(x[:4], .1), safe.compress(x[4:8], .1), safe.compress(x[8:], .1)]
    for parts in [frames[::-1], frames[:-1], frames + frames[-1:], frames[:2]+frames[:1]]:
        with pytest.raises(ValueError):
            neve.decompress_array(array._pack(3, x.shape, "group4", parts))
    with pytest.raises(ValueError):
        neve.array_info(array._pack(2, (1, 3, 7), "group4", frames[-1:]))
    blob = bytearray(array._pack(3, x.shape, "group4", frames))
    blob[5] = 8
    struct.pack_into("<I", blob, len(blob)-4, zlib.crc32(blob[:-4]))
    with pytest.raises(ValueError):
        neve.array_info(blob)


@pytest.mark.parametrize("slice_size,chosen", [(493, "slices"), (494, "stack")])
def test_balanced_boundary(slice_size, chosen):
    # Stack = 16 header+CRC, 4 length, 980 payload. Two 493-byte
    # payloads are exactly 1% larger including the extra index entry.
    calls = []

    def encode(x, **opts):
        calls.append(len(x))
        return bytes(980 if len(x) == 2 else slice_size)

    mode, trial = array._choose(np.zeros((2, 3, 4)), encode, {"ebmap": None}, balanced=True)
    assert calls == [2, 1, 1]
    assert mode == chosen and trial is not None


def test_balanced_sample_and_map():
    x = np.ones((9, 201, 231), dtype="f")
    limits = np.arange(x.size).reshape(x.shape)
    calls = []

    def encode(a, ebmap):
        calls.append(ebmap)
        return bytes(100)

    mode, trial = array._choose(x, encode, {"ebmap": limits}, balanced=True)
    assert mode == "stack" and trial is None
    assert len(calls) == 3
    np.testing.assert_array_equal(calls[0], limits[3:5, 4:196, 19:211])
    np.testing.assert_array_equal(calls[0], np.stack(calls[1:]))
    x[3:5] = np.nan
    calls.clear()
    assert array._choose(x, encode, {"ebmap": limits}, balanced=True) == ("stack", None)
    assert not calls


def test_old_native_backend_checks_later_groups(monkeypatch):
    rs = backend.neve_rs()
    if rs is None:
        pytest.skip("requires neve-rs")
    x = np.ones((4, 3, 5), dtype="f")
    x[2:] = np.arange(30).reshape(2, 3, 5)
    limits = np.full_like(x, .1)
    limits[-1, 1] = .01
    b = neve.compress_array(x, .1, layout="group2", ebmap=limits)
    _, _, spans = array._parse(b)
    assert [b[o+4] for o, _ in spans] == [3, 4]
    monkeypatch.setattr(rs, "HAS_VOXEL_BOUNDS", False, raising=False)
    with pytest.raises(ImportError, match="voxel"):
        neve.decompress_array(b, backend="rust")
    np.testing.assert_array_equal(neve.decompress_array(b, backend="rust", index=0), x[0])
    np.testing.assert_array_equal(neve.decompress_array(b, backend="auto"),
                                  neve.decompress_array(b, backend="numba"))


def test_layout_records():
    import csv
    from pathlib import Path

    def read(name):
        with (Path(__file__).resolve().parents[1]/"results"/name).open() as f:
            return list(csv.DictReader(f))

    def key(row):
        return row["sample"], row["field"], float(row["bound"])

    cases = read("layout_cases.csv")
    for split, filename, n in [("original", "grids.csv", 72), ("followup", "grids_validation.csv", 60),
                               ("imaging", "imaging.csv", 12), ("new", None, 60)]:
        group = {key(r): r for r in cases if r["split"] == split}
        assert len(group) == n
        assert all(0 <= float(r["worst_ratio"]) <= 1 for r in group.values())
        if filename:
            old = [r for r in read(filename) if r["codec"] == "hier2-auto"]
            assert len(old) == n
            for row in old:
                case = group[key(row)]
                assert case["auto"] == row["layout"]
                assert case[case["auto"]] == row["nbytes"]
    for prefix, split, count in [("layout_", "original", 24), ("layout_new_", "new", 20)]:
        mac, intel = (read(prefix+cpu+".csv") for cpu in ("m5", "i9"))
        assert len(mac) == len(intel) == count*7
        by_key = {key(r): r for r in cases if r["split"] == split}
        for a, b in zip(mac, intel):
            assert all(a[k] == b[k] for k in a if not k.endswith("_ns"))
            case = by_key[key(a)]
            assert case[a["layout"]] == a["nbytes"]
            request = a["requested"]
            expected = case[request] if request in ("auto", "balanced") else request
            assert a["layout"] == expected


def test_split_records():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]/"results"
    with (root/"split.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root/"rc_select.csv").open() as f:
        frozen = {r["stream_sha256"] for r in csv.DictReader(f)
                  if r["source"] in ("oisst", "ncep", "wrf", "athena")}
    assert len(rows) == 200 and len(frozen) == 16
    assert frozen <= {r["stream_sha256"] for r in rows if r["layout"] == "auto"}
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["threads"] == "1" and int(b["threads"]) > 1
        assert a["stream_sha256"] == b["stream_sha256"]
        assert 0 <= float(a["max_error"]) <= float(a["bound"])
        if a["layout"].startswith("split"):
            assert int(a["blobs"]) <= int(b["threads"])


def test_portability_manifest():
    import csv
    from pathlib import Path

    def read(stem):
        with (Path(__file__).resolve().parents[1]/"results"/(stem+".csv")).open() as f:
            return list(csv.DictReader(f))

    expected = [r for r in read("split") if r["threads"] == "1"] + read("relative")
    rows = read("array_portability")
    assert len(rows) == len(expected) == 114
    for row, source in zip(rows, expected, strict=True):
        for key in ("source", "sample", "field", "stream_sha256"):
            assert row[key] == source[key]
        assert row["mode"] == source.get("rtol", source["layout"])
        assert len(bytes.fromhex(row["decoded_sha256"])) == 32
    baseline = {r["stream_sha256"]: r["decoded_sha256"] for r in read("rc_select")}
    matched = [r for r in rows if r["stream_sha256"] in baseline]
    # One WRF auto trial also occurs as a forced slices stream.
    assert len({r["stream_sha256"] for r in matched}) == 16
    assert all(r["decoded_sha256"] == baseline[r["stream_sha256"]] for r in matched)
