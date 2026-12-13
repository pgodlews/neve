"""Refresh job: keep the provisional ERA5T copy (era5t/) current and promote months to
final ERA5 when ECMWF releases them.

    python -m neve.refresh --work DIR [--repo OWNER/NAME | --publish-dir DIR]
                           [--config FILE] [--profiles compact,standard,fine] [--vars t2m,..]
                           [--state FILE] [--token-file FILE] [--dry-run] [--backfill]

Meant to run every hour (cron or a systemd timer; cloud/neve-refresh.*) on a build
host. Each run:

1. reads ARCO-ERA5's attributes (one ~200-byte request): valid_time_stop (end of final
   ERA5) and valid_time_stop_era5t (end of ERA5T). If neither moved since the last
   successful run (the state file, default WORK/refresh-state.json), it stops there.
2. compares the published tree with what upstream holds:
   - a month published under era5t/ whose every day is now final is PROMOTED: built
     at the final paths (only the products not published there yet), its ERA5T and
     final day rows compared (source_sha256 per variable and day; the count of days
     that differ goes into the final manifest as "replaced_provisional"), then ONE
     commit adds the final files and deletes the month's era5t/ files;
   - every provisional month (not final, with ERA5T days) whose era5t/ copy is missing
     or out of date (other days, products or per-day ERA5/ERA5T labels) is REBUILT
     with the days released so far and replaced with ONE commit (its packs, manifest,
     and the deletion of era5t/ files it no longer has).
   Every commit also rewrites era5t/STATUS.json (upstream's dates and the provisional
   months), which neve-mcp's list_coverage reads.
3. records upstream's dates in the state file once everything succeeded, so the next
   run with the same dates does nothing. A failed month is retried on the next run.

Builds use neve.hw to pick strategy and processes for this machine, verify every pack
(build_month) and check each manifest against the unit's products (dispatch's rules: a
final unit holds whole months, a provisional one the first N days) before anything is
published. A lock file (WORK/refresh.lock) stops overlapping runs. --dry-run reads
upstream and the published tree and prints what would be built and committed, writing
nothing. --backfill ignores the state file: it plans every month (the first run on a
host does that anyway). The Hugging Face token comes from HF_TOKEN or --token-file
and is never printed.

Products (what each month holds): the config's "profiles" (default compact, standard,
fine) and "vars" (default all 18), or "products": "auto" for the products published
for the latest final month.
"""
import argparse, contextlib, datetime as dt, hashlib, json, os, pathlib, shutil, sys, time

from . import era5t, products as P
from .build import ARCO
from .products import PROVISIONAL

DEFAULTS = dict(profiles=["compact", "standard", "fine"], vars=None, products=None,
                repo="pgodlews/neve-era5", strategy="auto", workers=None,
                memory_budget=None, disk_budget=None, label="refresh")
STATUS = f"{PROVISIONAL}/STATUS.json"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- where it is published

class DirPublisher:
    """A local folder standing in for the Hugging Face dataset (tests, staging).
    commit() is all-or-nothing as far as a folder allows: every added file is copied
    next to its place first and every deleted file must exist, then all are moved."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.commits = []           # (message, added paths, deleted paths), oldest first

    def list(self, prefix):
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*")
                      if p.is_file() and not p.name.endswith(".commit-tmp"))

    def read(self, rel):
        p = self.root / rel
        return p.read_bytes() if p.is_file() else None

    def commit(self, add, delete, message):
        missing = [r for r in delete if not (self.root / r).is_file()]
        if missing:
            raise FileNotFoundError(f"commit deletes files that do not exist: {missing[:3]}")
        tmps = []
        try:
            for rel, src in add.items():
                dst = self.root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".commit-tmp")
                shutil.copyfile(src, tmp)
                tmps.append((tmp, dst))
        except BaseException:
            for tmp, _ in tmps:
                tmp.unlink(missing_ok=True)
            raise
        for tmp, dst in tmps:
            os.replace(tmp, dst)
        for rel in delete:
            (self.root / rel).unlink()
        self.commits.append((message, sorted(add), sorted(delete)))
        return hashlib.sha1(json.dumps(self.commits[-1]).encode()).hexdigest()


class HFPublisher:
    """The Hugging Face dataset: listings and reads (anonymous unless a token is given),
    and one create_commit per change (adds and deletes together, so a commit is never
    half applied)."""

    def __init__(self, repo, token=None, revision=None, cache_dir=None):
        from huggingface_hub import HfApi
        self.repo, self.revision, self.cache_dir = repo, revision, cache_dir
        self.api = HfApi(token=token or False)

    def list(self, prefix):
        from huggingface_hub.errors import EntryNotFoundError
        from huggingface_hub.hf_api import RepoFile
        try:
            return sorted(e.path for e in self.api.list_repo_tree(
                self.repo, path_in_repo=prefix, recursive=True, repo_type="dataset", revision=self.revision)
                if isinstance(e, RepoFile))
        except EntryNotFoundError:
            return []

    def read(self, rel):
        from huggingface_hub.errors import EntryNotFoundError
        try:
            p = self.api.hf_hub_download(self.repo, rel, repo_type="dataset", revision=self.revision,
                                         cache_dir=self.cache_dir)
        except EntryNotFoundError:
            return None
        return pathlib.Path(p).read_bytes()

    def commit(self, add, delete, message):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        ops = [CommitOperationAdd(rel, str(src)) for rel, src in sorted(add.items())]
        ops += [CommitOperationDelete(rel) for rel in sorted(delete)]
        info = self.api.create_commit(self.repo, repo_type="dataset", operations=ops,
                                      commit_message=message, revision=self.revision)
        return info.oid


def read_token(token_file=None):
    """The Hugging Face token: --token-file, else HF_TOKEN, else None. Never logged."""
    if token_file:
        return pathlib.Path(token_file).expanduser().read_text().strip() or None
    return os.environ.get("HF_TOKEN") or None


# ---------------------------------------------------------------- what is published

def wanted_products(cfg, pub):
    """The products every month should hold (config, or "auto": the latest final month's)."""
    if cfg.get("products") == "auto":
        months = {}
        for rel in pub.list("manifests"):
            name = rel.rsplit("/", 1)[-1]
            if name.endswith(".json"):
                months.setdefault(name[:7], []).append(rel)
        for m in sorted(months, reverse=True):
            got = set()
            for rel in months[m]:
                b = pub.read(rel)
                if b:
                    got |= set(P.covered(json.loads(b)))
            if got:
                return got
        raise RuntimeError("products: auto, but no final month is published to copy them from")
    if cfg.get("products"):
        return P.from_spec(cfg["products"]) if isinstance(cfg["products"], str) else \
            {P.Product(v, int(t)) for v, t in cfg["products"]}
    return P.for_profiles(cfg.get("profiles") or DEFAULTS["profiles"], cfg.get("vars"))


def published_era5t(pub):
    """{month: {"manifest": dict or None, "manifest_rel": path, "files": [paths]}} of
    the era5t/ tree (STATUS.json aside)."""
    out = {}
    for rel in pub.list(PROVISIONAL):
        if rel == STATUS:
            continue
        r = P.parse_any(rel)
        if r and r[2]:
            out.setdefault(r[1], {"files": []})["files"].append(rel)
        elif rel.startswith(f"{PROVISIONAL}/manifests/") and rel.endswith(".json"):
            m = rel.rsplit("/", 1)[-1][:7]
            out.setdefault(m, {"files": []})["files"].append(rel)
            out[m]["manifest_rel"] = rel
    for m, d in out.items():
        b = pub.read(d["manifest_rel"]) if d.get("manifest_rel") else None
        d["manifest"] = json.loads(b) if b else None
    return out


def _rows_by_product(manifest):
    days = {}
    for r in manifest.get("days") or ():
        days.setdefault((r.get("var"), r.get("tier")), {})[r.get("date")] = r.get("product")
    return days


def up_to_date(month, n, up, want, pub_month):
    """Is the published era5t/ copy of `month` what upstream holds now: the first n days,
    every wanted product (and no other), each day labelled era5/era5t as upstream says?
    Returns (True, "") or (False, why)."""
    m = (pub_month or {}).get("manifest")
    if not m:
        return False, "not published"
    have = P.provisional_covered(m)
    if set(have) != set(want):
        return False, f"products differ ({len(have)} published, {len(want)} wanted)"
    if sorted((pub_month or {}).get("files", [])) != sorted(list(have.values()) + [P.manifest_path(f"{month}.era5t")]):
        return False, "files differ from its manifest"
    labels = dict(zip(P.first_days(month, n), era5t.day_products(month, n, up)))
    for key, days in _rows_by_product(m).items():
        if days != labels:
            got = sorted(days)
            return False, (f"days 1-{len(got)} published, 1-{n} held upstream" if len(got) != n
                           else "ERA5/ERA5T labels changed")
    return True, ""


def make_plan(up, want, era5t_pub):
    """What to do: {"promote": [months], "rebuild": [(month, days, why)], "current":
    [months], "stray": [months]} (oldest first)."""
    held = dict(era5t.provisional_months(up))
    plan = {"promote": [], "rebuild": [], "current": [], "stray": []}
    for m in sorted(era5t_pub):
        if era5t.is_final(m, up):
            plan["promote"].append(m)
        elif m not in held:
            plan["stray"].append(m)           # beyond upstream's ERA5T: never deleted here
    for m, n in held.items():
        ok, why = up_to_date(m, n, up, want, era5t_pub.get(m))
        if ok:
            plan["current"].append(m)
        else:
            plan["rebuild"].append((m, n, why))
    return plan


# ---------------------------------------------------------------- building

def build_unit(unit, prods, days, src, work, cfg, log, builder=None):
    """Build `unit` (final or provisional) for `prods` with this machine's plan, then
    check its manifest as the dispatcher would and every file against its SHA-256.
    Returns (manifest, manifest path, output folder)."""
    from . import dispatch, hw, plan as planner
    from .build import build_month
    builder = builder or build_month
    tiers = P.tiers_by_var(prods)
    vars_ = [v for v in ARCO if v in tiers]
    out = pathlib.Path(work) / "build" / unit
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    mach = hw.machine(out, hw.parse_size(cfg.get("memory_budget")), hw.parse_size(cfg.get("disk_budget")))
    hp = hw.choose(mach, tiers, vars_, days or 31, cfg.get("workers"), cfg.get("strategy") or "auto",
                   months_in_flight=1)
    log(f"{unit}: {len(prods)} products, {days or 'all'} days; machine: {mach}; plan: {hp}")
    manifest, mpath = builder(unit, out, tiers, vars_, days, hp.workers, cfg.get("label") or "refresh",
                              log=log, strategy=hp.strategy, source=src)
    ucfg = planner.unit_config(prods)
    if days:
        ucfg["days"] = days
    dispatch.check_manifest(unit, ucfg, manifest)
    for f in manifest["files"]:
        if dispatch.sha_file(out / f["path"]) != f["sha256"]:
            raise RuntimeError(f"{unit}/{f['path']}: file does not match its manifest")
    return manifest, mpath, out


def compare_days(t5_manifest, final_rows):
    """ERA5T vs final ERA5, per variable and day, by source_sha256 (the hash of the
    float32 day as fetched): what replaced_provisional records."""
    t5 = {(r["var"], r["date"]): r["source_sha256"] for r in t5_manifest.get("days") or ()}
    fin = {(r["var"], r["date"]): r["source_sha256"] for r in final_rows}
    common = sorted(set(t5) & set(fin))
    diff = [k for k in common if t5[k] != fin[k]]
    by_var = {}
    for v, _ in diff:
        by_var[v] = by_var.get(v, 0) + 1
    return dict(days_compared=len({d for _, d in common}), days_differing=len({d for _, d in diff}),
                dates_differing=sorted({d for _, d in diff}), variables_differing=dict(sorted(by_var.items())),
                variable_days_compared=len(common),
                era5t_days=len({r["date"] for r in t5_manifest.get("days") or () if r.get("product") == "era5t"}),
                era5t_content_sha256=t5_manifest.get("content_sha256"),
                era5t_created_utc=t5_manifest.get("created_utc"), promoted_utc=now())


class Refresher:
    def __init__(self, cfg, pub, upstream, source_factory, work, log=_log, builder=None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.pub, self.upstream, self.source_factory = pub, upstream, source_factory
        self.work = pathlib.Path(work)
        self.log, self.builder = log, builder
        self._src = None
        self.status = None

    def source(self):
        if self._src is None:
            self._src = self.source_factory()
        return self._src

    # -- STATUS.json: upstream's dates and the provisional months, in every commit
    def _load_status(self):
        b = self.pub.read(STATUS)
        try:
            self.status = json.loads(b) if b else {}
        except ValueError:
            self.status = {}
        self.status.setdefault("months", {})

    def _status_file(self, up, months):
        """era5t/STATUS.json as it will be after this commit (`months`: the provisional
        months then). self.status takes it only once the commit went through."""
        new = dict(self.status, months=months, final_until=up.final_until, era5t_until=up.era5t_until,
                   arco_last_updated=up.last_updated, updated_utc=now(),
                   note="provisional ERA5T under era5t/: preliminary, replaced by final ERA5 "
                        "about 2-3 months later (neve.refresh)")
        p = self.work / "commit" / "STATUS.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(new, indent=1, sort_keys=True))
        return p, new

    def rebuild(self, month, n, up, want, pub_month):
        unit = f"{month}.era5t"
        manifest, mpath, out = build_unit(unit, want, n, self.source(), self.work, self.cfg, self.log, self.builder)
        add = {f["path"]: out / f["path"] for f in manifest["files"]}
        add[P.manifest_path(unit)] = mpath
        delete = sorted(set((pub_month or {}).get("files", [])) - set(add))
        prov = manifest["provisional"]
        months = dict(self.status["months"])
        months[month] = dict(first_date=prov["first_date"], last_date=prov["last_date"], days=prov["days"],
                             era5t_from=prov["era5t_from"], products=len(want),
                             content_sha256=manifest["content_sha256"])
        add[STATUS], status = self._status_file(up, months)
        oid = self.pub.commit(add, delete, f"ERA5T {month}: days 1-{n} (to {prov['last_date']}), "
                                           f"{len(want)} products")
        self.status = status
        self.log(f"{month}: provisional copy committed ({len(add)} files added, {len(delete)} removed): {oid}")
        shutil.rmtree(out, ignore_errors=True)
        return oid

    def promote(self, month, up, want, pub_month):
        """Final ERA5 for `month` in, its era5t/ copy out: one commit, never one without
        the other. Only the products not published at the final paths are built."""
        t5m = (pub_month or {}).get("manifest")
        t5_files = sorted((pub_month or {}).get("files", []))
        if not t5_files:
            raise RuntimeError(f"{month}: nothing under era5t/ to promote")
        finals = {}
        for rel in self.pub.list(f"manifests/{month[:4]}"):
            name = rel.rsplit("/", 1)[-1]
            if name.startswith(f"{month}.") and name.endswith(".json"):     # main and add-on manifests
                finals[rel] = json.loads(self.pub.read(rel))
        present = set().union(*(set(P.covered(m)) for m in finals.values())) if finals else set()
        missing = sorted(set(want) - present)
        rows = [r for m in finals.values() for r in m.get("days") or ()]
        add = {}
        if missing:
            unit = month
            k = 1
            while P.manifest_path(unit) in finals:
                unit = f"{month}.final" + (str(k) if k > 1 else "")
                k += 1
            manifest, mpath, out = build_unit(unit, set(missing), None, self.source(), self.work, self.cfg,
                                              self.log, self.builder)
            rows += manifest["days"]
            add = {f["path"]: out / f["path"] for f in manifest["files"]}
            target, tpath = manifest, mpath
            add[P.manifest_path(unit)] = mpath
        else:
            # every product is final already (say, built by the dispatcher): the record
            # goes into that month's main (or first) manifest
            rel = P.manifest_path(month) if P.manifest_path(month) in finals else sorted(finals)[0]
            target = finals[rel]
            tpath = self.work / "commit" / "manifests" / rel.rsplit("/", 1)[-1]
            tpath.parent.mkdir(parents=True, exist_ok=True)
            add[rel] = tpath
            out = None
        rec = compare_days(t5m or {}, rows)
        rec["era5t_files_removed"] = len(t5_files)
        target["replaced_provisional"] = rec
        tpath.write_text(json.dumps(target, indent=1))
        months = {k: v for k, v in self.status["months"].items() if k != month}
        add[STATUS], status = self._status_file(up, months)
        if not (set(add) - {STATUS}) or not t5_files:
            raise RuntimeError(f"{month}: promotion must add final files and remove era5t/ files together")
        oid = self.pub.commit(add, t5_files, f"Final ERA5 {month}: replaces ERA5T ({rec['days_differing']} of "
                                             f"{rec['days_compared']} days differed); era5t/{month} removed")
        self.status = status
        self.log(f"{month}: promoted to final ({len(missing)} products built, {rec['days_differing']} of "
                 f"{rec['days_compared']} days differed from ERA5T, {len(t5_files)} era5t/ files removed): {oid}")
        if out is not None:
            shutil.rmtree(out, ignore_errors=True)
        return oid

    def run(self, state=None, dry_run=False, backfill=False):
        """One refresh. state: the previous run's record (dict). Returns (exit code,
        new state or None when it must not be written)."""
        up = self.upstream()
        self.log(f"upstream: final ERA5 until {up.final_until}, ERA5T until {up.era5t_until} "
                 f"(updated {up.last_updated or '?'})")
        last = (state or {}).get("upstream") or {}
        same = last.get("final_until") == up.final_until and last.get("era5t_until") == up.era5t_until
        if same and (state or {}).get("ok") and not backfill:
            self.log("upstream unchanged since the last successful run: nothing to do")
            return 0, dict(state, checked_utc=now())
        want = wanted_products(self.cfg, self.pub)
        pubt5 = published_era5t(self.pub)
        plan = make_plan(up, want, pubt5)
        self.log(f"products per month: {len(want)}; provisional months upstream: "
                 f"{', '.join(f'{m} (days 1-{n})' for m, n in era5t.provisional_months(up)) or 'none'}")
        for m in plan["stray"]:
            self.log(f"WARNING {m}: published under era5t/ but upstream holds no ERA5T for it; left as is")
        for m in plan["current"]:
            self.log(f"{m}: era5t/ copy is up to date")
        for m in plan["promote"]:
            self.log(f"{m}: final upstream: {'would promote' if dry_run else 'promoting'} "
                     f"(build final, compare, remove {len(pubt5[m]['files'])} era5t/ files in one commit)")
        for m, n, why in plan["rebuild"]:
            self.log(f"{m}: {'would rebuild' if dry_run else 'rebuilding'} provisional days 1-{n} ({why})")
        if dry_run:
            self._estimate(plan, want)
            return 0, None
        if (plan["promote"] or plan["rebuild"]) and self._src is None:
            src_up = era5t.from_source(self.source())
            if (src_up.final_until, src_up.era5t_until) != (up.final_until, up.era5t_until):
                self.log(f"upstream moved while opening the store ({src_up}): planning again")
                up = src_up._replace(last_updated=up.last_updated)
                plan = make_plan(up, want, pubt5)
        seen, held_back = up, None
        if plan["promote"] or plan["rebuild"]:
            done = [((v or {}).get("manifest") or {}).get("provisional", {}).get("last_date") for v in pubt5.values()]
            done = [d for d in done if d]
            start = (dt.date.fromisoformat(max(done)) + dt.timedelta(days=1)).isoformat() if done else "1900-01-01"
            up2, held_back = era5t.complete_until(up, self.source(), start)
            if held_back:
                self.log(f"WARNING upstream lists ERA5T to {up.era5t_until} but {held_back} holds no values yet: "
                         f"publishing to {up2.era5t_until}; checked again next run")
                up = up2
                plan = make_plan(up, want, pubt5)
                for m, n, why in plan["rebuild"]:
                    self.log(f"{m}: rebuilding provisional days 1-{n} ({why})")
        self._load_status()
        failed = []
        for m in plan["promote"]:
            try:
                self.promote(m, up, want, pubt5[m])
            except Exception as e:
                failed.append(m); self.log(f"ERROR {m}: promotion failed: {type(e).__name__}: {e}")
        for m, n, _ in plan["rebuild"]:
            try:
                self.rebuild(m, n, up, want, pubt5.get(m))
            except Exception as e:
                failed.append(m); self.log(f"ERROR {m}: rebuild failed: {type(e).__name__}: {e}")
        if failed:
            self.log(f"{len(failed)} month(s) failed ({', '.join(failed)}): the next run retries them")
        new = dict(upstream=seen._asdict(), ok=not failed and not held_back, checked_utc=now(),
                   changed_utc=now(), failed=failed, held_back=held_back)
        return (1 if failed else 0), new

    def _estimate(self, plan, want):
        """Dry run: this machine's build plan for each unit (nothing is built)."""
        from . import hw
        tiers = P.tiers_by_var(want)
        vars_ = [v for v in ARCO if v in tiers]
        mach = hw.machine(self.work, hw.parse_size(self.cfg.get("memory_budget")),
                          hw.parse_size(self.cfg.get("disk_budget")))
        self.log(f"machine: {mach}")
        for m, n, _ in plan["rebuild"]:
            hp = hw.choose(mach, tiers, vars_, n, self.cfg.get("workers"), self.cfg.get("strategy") or "auto",
                           months_in_flight=1)
            self.log(f"  {m}.era5t: {n} days x {len(want)} products -> era5t/ ({hp.strategy}, "
                     f"{hp.workers} processes, est. peak {hp.est_peak / 1e9:.1f} GB, disk {hp.est_disk / 1e9:.1f} GB)")
        for m in plan["promote"]:
            self.log(f"  {m}: final build of the products not yet published at the final paths, "
                     "then one commit adding them and removing era5t/")
        if not (plan["rebuild"] or plan["promote"]):
            self.log("nothing to build")


@contextlib.contextmanager
def lock(path):
    """An exclusive, non-blocking lock file: yields True if this run holds it, False if
    another run does (it is released when the process ends, even on a crash)."""
    import fcntl
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        f.seek(0); f.truncate(); f.write(f"{os.getpid()} {now()}\n"); f.flush()
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()


def load_state(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (FileNotFoundError, ValueError):
        return {}


def save_state(path, st):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True))
    os.replace(tmp, p)


def main(argv=None, upstream=None, source_factory=None, log=_log):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True, help="build and state folder (a fast disk with room for a month)")
    ap.add_argument("--config", help="JSON: profiles, vars or products, repo, strategy, workers, budgets")
    ap.add_argument("--repo", help="Hugging Face dataset (default pgodlews/neve-era5)")
    ap.add_argument("--publish-dir", help="publish to this folder instead of Hugging Face")
    ap.add_argument("--profiles", help="e.g. compact,standard,fine")
    ap.add_argument("--vars", help="only these variables, e.g. t2m,tp")
    ap.add_argument("--products", help="'auto' (as the latest final month) or var:tier[:tier],...")
    ap.add_argument("--state", help="state file (default WORK/refresh-state.json)")
    ap.add_argument("--token-file", help="file holding the Hugging Face token (default: $HF_TOKEN)")
    ap.add_argument("--strategy", choices=("auto", "normal", "low-memory", "micro"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--dry-run", action="store_true", help="print what would be built and committed; write nothing")
    ap.add_argument("--backfill", action="store_true",
                    help="ignore the state file: bring every provisional month up to date now")
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    if a.config:
        cfg.update(json.loads(pathlib.Path(a.config).read_text()))
    for k in ("repo", "strategy", "workers", "products"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.profiles:
        cfg["profiles"] = a.profiles.split(",")
    if a.vars:
        cfg["vars"] = a.vars.split(",")
    work = pathlib.Path(a.work)
    state_path = pathlib.Path(a.state) if a.state else work / "refresh-state.json"
    with lock(work / "refresh.lock") as got:
        if not got:
            log("another refresh run holds the lock: exiting")
            return 0
        if a.publish_dir:
            pub = DirPublisher(a.publish_dir)
        else:
            token = read_token(a.token_file)
            if not token and not a.dry_run:
                log("no Hugging Face token (HF_TOKEN or --token-file): use --dry-run, or give one")
                return 2
            pub = HFPublisher(cfg["repo"], token, cache_dir=str(work / "hf-cache"))
        if upstream is None:
            upstream = era5t.read_attrs
        if source_factory is None:
            from .build import Source
            source_factory = Source
        r = Refresher(cfg, pub, upstream, source_factory, work, log)
        code, st = r.run(load_state(state_path), dry_run=a.dry_run, backfill=a.backfill)
        if st is not None and not a.dry_run:
            save_state(state_path, st)
        return code


if __name__ == "__main__":
    sys.exit(main())
