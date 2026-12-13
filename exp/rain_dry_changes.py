"""Which published rain days changed with the neve 0.4.0 dry threshold (build.DRY_BELOW).

    python exp/rain_dry_changes.py OUT.csv [--old-rev REV] [--repo pgodlews/neve-era5]

For every month, compares the manifest of the original rain build (manifests/YYYY/YYYY-MM.tp.json,
read at --old-rev, the Hugging Face commit before the old manifests were removed) with the
rebuild's (YYYY-MM.tpdry.json, at main), day by day and tier by tier, on decoded_sha256: the
hash of the decoded values. One row per day and tier:

    date, tier, eb_m, changed, old_decoded_sha256, new_decoded_sha256, source_same, new_max_err_over_eb

changed = 1 where the decoded values differ: ERA5 stored dry rain as a small positive packing
offset on that day, which neve <= 0.3.x coded as light rain. source_same checks both builds
read the same ERA5 values. A summary per year goes to stderr.
"""
import argparse, collections, csv, json, sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download


def manifest(repo, path, rev):
    return json.load(open(hf_hub_download(repo, path, repo_type="dataset", revision=rev)))


def month_rows(repo, m, old_rev):
    y = m[:4]
    old = manifest(repo, f"manifests/{y}/{m}.tp.json", old_rev)
    new = manifest(repo, f"manifests/{y}/{m}.tpdry.json", "main")
    a = {(r["date"], r["tier"]): r for r in old["days"] if r["var"] == "tp"}
    b = {(r["date"], r["tier"]): r for r in new["days"] if r["var"] == "tp"}
    if set(a) != set(b):
        raise RuntimeError(f"{m}: days or tiers differ between the manifests")
    return [dict(date=d, tier=t, eb_m=b[(d, t)]["eb"], changed=int(a[(d, t)]["decoded_sha256"] != b[(d, t)]["decoded_sha256"]),
                 old_decoded_sha256=a[(d, t)]["decoded_sha256"], new_decoded_sha256=b[(d, t)]["decoded_sha256"],
                 source_same=int(a[(d, t)]["source_sha256"] == b[(d, t)]["source_sha256"]),
                 new_max_err_over_eb=b[(d, t)]["max_err_over_eb"])
            for d, t in sorted(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--repo", default="pgodlews/neve-era5")
    ap.add_argument("--old-rev", default="main", help="revision holding the original .tp manifests")
    a = ap.parse_args()
    api = HfApi()
    old_rev = api.dataset_info(a.repo, revision=a.old_rev).sha
    files = [f for f in api.list_repo_files(a.repo, repo_type="dataset", revision="main") if f.endswith(".tpdry.json")]
    months = sorted(f.rsplit("/", 1)[-1][:7] for f in files)
    with ThreadPoolExecutor(16) as ex:
        rows = [r for part in ex.map(lambda m: month_rows(a.repo, m, old_rev), months) for r in part]
    with open(a.out, "w", newline="") as fh:
        fh.write(f"# old manifests at {a.repo}@{old_rev}; new at main; {len(months)} months\n")
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    per = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if r["tier"] == 2:
            per[r["date"][:4]][0] += r["changed"]; per[r["date"][:4]][1] += 1
    days = sum(v[1] for v in per.values()); ch = sum(v[0] for v in per.values())
    bad_src = sum(1 for r in rows if not r["source_same"])
    tiers_agree = all(x == y for x, y in zip(
        [r["changed"] for r in rows if r["tier"] == 2], [r["changed"] for r in rows if r["tier"] == 4]))
    print(f"{len(months)} months, {days} days: {ch} changed ({100 * ch / days:.1f} %); "
          f"source differs on {bad_src} rows; tiers 2 and 4 change on the same days: {tiers_agree}; "
          f"worst error/bound {max(r['new_max_err_over_eb'] for r in rows):.6f}", file=sys.stderr)
    for y in sorted(per):
        print(f"  {y}: {per[y][0]:3d} of {per[y][1]} days", file=sys.stderr)


if __name__ == "__main__":
    main()
