"""Uploader: commit finished months from the dispatcher's staging area to Hugging Face.

  python -m neve.upload STATE_DIR REPO_ID [--batch 6] [--yes] [--shard i/n]

Without --yes it is a dry run: it lists what would be committed and checks every
staged file against the manifest's SHA-256. With --yes it needs HF_TOKEN in the
environment and the huggingface_hub package; each commit holds up to --batch
months, after which the staged files are deleted and the unit is marked uploaded.
"""
import argparse, hashlib, json, pathlib, shutil, sqlite3, sys, time


def staged_units(state):
    c = sqlite3.connect(pathlib.Path(state) / "state.db", isolation_level=None)
    c.execute("create table if not exists uploaded (unit text primary key, commit_id text, at real)")
    rows = c.execute("""select u.unit, r.manifest from units u join results r
                        on r.unit = u.unit and r.primary_copy = 1
                        where u.state = 'done' and u.unit not in (select unit from uploaded)
                        order by u.unit""").fetchall()
    return c, [(u, json.loads(m)) for u, m in rows]


def check(stage, unit, manifest):
    files = [(f["path"], f["sha256"]) for f in manifest["files"]]
    for rel, want in files:
        p = stage / unit / rel
        if hashlib.sha256(p.read_bytes()).hexdigest() != want:
            raise RuntimeError(f"{unit}/{rel}: staged file does not match its manifest")
    mp = stage / unit / f"manifests/{unit[:4]}/{unit}.json"
    if not mp.exists():
        raise RuntimeError(f"{unit}: manifest file missing")
    return [rel for rel, _ in files] + [f"manifests/{unit[:4]}/{unit}.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state"); ap.add_argument("repo")
    ap.add_argument("--batch", type=int, default=6); ap.add_argument("--yes", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: handle only units whose index %% n == i, so n "
                    "uploaders can run side by side without touching the same months")
    a = ap.parse_args()
    stage = pathlib.Path(a.state) / "staging"
    c, units = staged_units(a.state)
    si, sn = map(int, a.shard.split("/"))
    units = [(u, m) for u, m in units if int(hashlib.sha256(u.encode()).hexdigest(), 16) % sn == si]
    if not units:
        print("nothing to upload"); return
    for i in range(0, len(units), a.batch):
        batch = units[i:i + a.batch]
        ops, size = [], 0
        for unit, m in batch:
            for rel in check(stage, unit, m):
                p = stage / unit / rel
                ops.append((rel, p)); size += p.stat().st_size
        names = ", ".join(u for u, _ in batch)
        if not a.yes:
            print(f"[dry run] would commit {len(ops)} files, {size / 1e6:.0f} MB: {names}")
            continue
        from huggingface_hub import HfApi, CommitOperationAdd
        api = HfApi()
        info = api.create_commit(a.repo, repo_type="dataset",
                                 operations=[CommitOperationAdd(rel, str(p)) for rel, p in ops],
                                 commit_message=f"Add {names}")
        for unit, _ in batch:
            c.execute("insert into uploaded values (?, ?, ?)", (unit, info.oid, time.time()))
            shutil.rmtree(stage / unit, ignore_errors=True)
        print(f"committed {names}: {info.oid}")


if __name__ == "__main__":
    main()
