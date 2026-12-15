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
