"""End-to-end HTTP/SQLite tests for ERA5-Land NVPK dispatcher."""
from __future__ import annotations

import hashlib
import json
import pathlib
import threading
import urllib.parse

import requests

from neve import era5land_dispatch as disp


def test_dispatcher_http_lifecycle(tmp_path: pathlib.Path):
    state_dir = tmp_path / "state"
    db = disp.StateDB(state_dir)
    tok = db.issue_token("oci-w1")

    # Enqueue 1 arco unit + 1 cds unit + static
    cfg_arco = {"year": 2022, "month": 7, "vars": ["t2m"], "tiers": {"t2m": ["compact", "standard"]}}
    cfg_cds = {"year": 2022, "month": 7, "vars": ["e"], "tiers": {"e": ["compact", "standard"]}}
    assert db.enqueue("2022-07.t2m", "arco", cfg_arco)
    assert db.enqueue("2022-07.cds10", "cds", cfg_cds)

    srv = disp.make_server(db, "127.0.0.1", 0, lease_s=600, min_free_gb=0.0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"Authorization": f"Bearer {tok}"}

    try:
        # Unauthorized rejected
        assert requests.post(f"{base}/claim", json={"sources": ["arco"]}).status_code == 401

        # Claim only arco -> gets 2022-07.t2m
        r = requests.post(f"{base}/claim", headers=hdr, json={"sources": ["arco"]})
        assert r.status_code == 200
        job = r.json()
        assert job["unit"] == "2022-07.t2m"
        assert job["source"] == "arco"

        # Second arco claim -> 204 (cds unit not handed to arco worker)
        assert requests.post(f"{base}/claim", headers=hdr, json={"sources": ["arco"]}).status_code == 204

        # Heartbeat works
        assert requests.post(f"{base}/heartbeat", headers=hdr, json={"unit": "2022-07.t2m"}).status_code == 200

        # Bad SHA-256 rejected with 422
        rel0 = "compact/t2m/t2m_2022-07.nvpk"
        bad = requests.put(
            f"{base}/files/2022-07.t2m/{urllib.parse.quote(rel0)}",
            headers={**hdr, "X-SHA256": "0" * 64},
            data=b"fake-nvpk-bytes",
        )
        assert bad.status_code == 422

        # Unexpected path rejected with 400
        unexp = requests.put(
            f"{base}/files/2022-07.t2m/{urllib.parse.quote('fine/t2m/t2m_2022-07.nvpk')}",
            headers={**hdr, "X-SHA256": hashlib.sha256(b"x").hexdigest()},
            data=b"x",
        )
        assert unexp.status_code == 400

        # Upload all 3 expected files cleanly
        expected = disp.expected_paths_for_unit("2022-07.t2m", cfg_arco)
        assert expected == [
            "compact/t2m/t2m_2022-07.nvpk",
            "manifests/t2m/t2m_2022-07.json",
            "standard/t2m/t2m_2022-07.nvpk",
        ]
        hashes = {}
        for rel in expected:
            payload = json.dumps({"rel": rel}).encode() if rel.endswith(".json") else b"NVPK" + rel.encode()
            sha = hashlib.sha256(payload).hexdigest()
            hashes[rel] = sha
            pr = requests.put(
                f"{base}/files/2022-07.t2m/{urllib.parse.quote(rel)}",
                headers={**hdr, "X-SHA256": sha},
                data=payload,
            )
            assert pr.status_code == 200, pr.text

        # Complete unit -> becomes staged
        cr = requests.post(f"{base}/complete", headers=hdr, json={"unit": "2022-07.t2m", "hashes": hashes})
        assert cr.status_code == 200, cr.text

        # Verify status & staging list
        st = requests.get(f"{base}/status").json()
        assert st["totals"]["staged"] == 1
        assert st["totals"]["pending"] == 1
        staged = db.list_staged(limit=10)
        assert [s["unit"] for s in staged] == ["2022-07.t2m"]

        # Mark uploaded -> deletes staging dir
        db.mark_uploaded(["2022-07.t2m"], "abc123def456")
        assert not db.staging_dir("2022-07.t2m").exists()
        assert db.summary()["totals"]["uploaded"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_fail_and_release_only_touch_a_unit_the_worker_holds(tmp_path: pathlib.Path):
    """A unit name from a request never reaches the file system unchecked, and /fail or
    /release for a unit the worker has no lease on changes nothing (a late /fail after a
    /complete whose reply was lost must not destroy the staged unit)."""
    state_dir = tmp_path / "state"
    db = disp.StateDB(state_dir)
    tok_a, tok_b = db.issue_token("worker-a"), db.issue_token("worker-b")
    cfg = {"year": 2022, "month": 7, "vars": ["t2m"], "tiers": {"t2m": ["compact"]}}
    assert db.enqueue("2022-07.t2m", "arco", cfg)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")

    srv = disp.make_server(db, "127.0.0.1", 0, lease_s=600, min_free_gb=0.0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    a, b = {"Authorization": f"Bearer {tok_a}"}, {"Authorization": f"Bearer {tok_b}"}
    try:
        # names that would leave the staging folder are refused on every route that takes one
        for route in ("/release", "/fail", "/heartbeat", "/complete"):
            for name in ("../../victim", str(victim), "", "2022-07.t2m/../../../victim"):
                assert requests.post(f"{base}{route}", headers=a, json={"unit": name}).status_code == 400
        assert (victim / "keep.txt").read_text() == "keep"
        for name in ("../../victim", str(victim)):
            try:
                db.staging_dir(name)
            except ValueError:
                pass
            else:
                raise AssertionError(name)

        assert requests.post(f"{base}/claim", headers=a, json={"sources": ["arco"]}).json()["unit"] == "2022-07.t2m"
        hashes = {}
        for rel in disp.expected_paths_for_unit("2022-07.t2m", cfg):
            payload = b"NVPK" + rel.encode()
            hashes[rel] = hashlib.sha256(payload).hexdigest()
            assert requests.put(f"{base}/files/2022-07.t2m/{urllib.parse.quote(rel)}",
                                headers={**a, "X-SHA256": hashes[rel]}, data=payload).status_code == 200
        staged_file = db.staging_dir("2022-07.t2m") / "compact/t2m/t2m_2022-07.nvpk"

        # another worker cannot release or fail it
        for route in ("/release", "/fail"):
            r = requests.post(f"{base}{route}", headers=b, json={"unit": "2022-07.t2m"})
            assert r.status_code == 200 and r.json() == {"ok": False}
        assert staged_file.is_file() and db.summary()["totals"]["leased"] == 1

        # staged: a late /fail or /release from its own worker is ignored
        assert requests.post(f"{base}/complete", headers=a, json={"unit": "2022-07.t2m", "hashes": hashes}).status_code == 200
        for route in ("/fail", "/release"):
            assert requests.post(f"{base}{route}", headers=a, json={"unit": "2022-07.t2m"}).json() == {"ok": False}
        assert staged_file.is_file() and db.summary()["totals"]["staged"] == 1

        # uploaded: still ignored, and a second mark_uploaded does not change the commit id
        db.mark_uploaded(["2022-07.t2m"], "commit-1")
        assert requests.post(f"{base}/fail", headers=a, json={"unit": "2022-07.t2m"}).json() == {"ok": False}
        db.mark_uploaded(["2022-07.t2m"], "commit-2")
        totals = db.summary()["totals"]
        assert totals["uploaded"] == 1 and totals.get("pending", 0) == 0
        with db._conn() as con:
            assert con.execute("SELECT commit_id FROM units").fetchone()["commit_id"] == "commit-1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_leased_unit_can_still_be_failed_and_released(tmp_path: pathlib.Path):
    db = disp.StateDB(tmp_path / "state")
    cfg = {"year": 2022, "month": 7, "vars": ["t2m"], "tiers": {"t2m": ["compact"]}}
    assert db.enqueue("2022-07.t2m", "arco", cfg)
    assert db.claim("w", ["arco"], 600, 0.0)[0] == "ok"
    db.staging_dir("2022-07.t2m").mkdir(parents=True)
    assert db.release("2022-07.t2m", "w", "stopping") is True
    assert not db.staging_dir("2022-07.t2m").exists() and db.summary()["totals"]["pending"] == 1
    assert db.claim("w", ["arco"], 600, 0.0)[0] == "ok"
    assert db.fail("2022-07.t2m", "w", "boom") is True
    assert db.fail("2022-07.t2m", "w", "boom") is False       # no lease any more
