"""Download a sample of ERA5's ensemble spread from CEDA.

ERA5 runs a 10-member ensemble alongside the main reanalysis; the spread between
members is ECMWF's own estimate of how uncertain each value is, per point and
per 3 hours. CEDA mirrors it from 1979 (enda/es_sfc), for 10 surface variables.

Files are saved as they come, one global netCDF per variable per 3 hours:
    OUT/<YYYY-MM-DD>/<suffix>/<HH>.nc

Auth: CEDA archive token from $CEDA_TOKEN or the macOS Keychain item
"ceda-archive-token".

usage: python src/fetch_spread.py OUT START_DATE DAYS [suffix,suffix,...]
    e.g. python src/fetch_spread.py $D/spread 2025-01-20 7
"""
import datetime as dt, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import requests

BASE = "https://dap.ceda.ac.uk/badc/ecmwf-era5/data/enda/es_sfc"
SUFFIXES = ["2t", "2d", "skt", "sst", "10u", "10v", "msl", "tcc", "tcwv"]


def token():
    t = os.environ.get("CEDA_TOKEN", "").strip()
    if not t and sys.platform == "darwin":
        t = subprocess.run(["security", "find-generic-password", "-s", "ceda-archive-token", "-w"],
                           capture_output=True, text=True).stdout.strip()
    if not t:
        sys.exit("No CEDA token: set CEDA_TOKEN or save it in Keychain as ceda-archive-token.")
    return t


def main():
    out, start, days = pathlib.Path(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]), int(sys.argv[3])
    sufs = sys.argv[4].split(",") if len(sys.argv) > 4 else SUFFIXES
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token()}"
    r = s.head("https://dap.ceda.ac.uk/badc/ARCHIVE_INFO/ACCESS_TEST/RESTRICTED/TOKEN_CHECK",
               allow_redirects=False, timeout=30)
    if r.status_code != 200:
        sys.exit(f"CEDA refused the token (HTTP {r.status_code}): it lasts 3 days; make a new one.")
    jobs = []
    for d in range(days):
        day = start + dt.timedelta(days=d)
        for suf in sufs:
            for h in range(0, 24, 3):
                dest = out / day.isoformat() / suf / f"{h:02d}.nc"
                if not dest.exists():
                    url = f"{BASE}/{day:%Y/%m/%d}/ecmwf-era5_enda_es_sfc_{day:%Y%m%d}{h:02d}00.{suf}.nc"
                    jobs.append((url, dest))

    def get(job):
        url, dest = job
        r = s.get(url, allow_redirects=False, timeout=(15, 120))
        if r.status_code != 200:
            return f"{r.status_code} {url}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part"); tmp.write_bytes(r.content); tmp.rename(dest)
        return None

    with ThreadPoolExecutor(8) as ex:
        errs = [e for e in ex.map(get, jobs) if e]
    print(f"{len(jobs) - len(errs)} files fetched, {len(errs)} failed")
    for e in errs[:10]:
        print(" ", e)


if __name__ == "__main__":
    main()
