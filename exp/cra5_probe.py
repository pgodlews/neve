"""CRA5 (neural ERA5 compression, Han et al. 2024) on hours read straight from
ARCO-ERA5: compressed size per hour and its errors on the 9 surface variables.

Runs in CRA5's own environment (torch 2.1, numpy 1.25) with the CRA5 repo
installed; not part of neve. usage: python cra5_probe.py OUT.json TIME [TIME ...]
"""
import json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import xarray as xr

from cra5.api.cra5_api import cra5_api

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
PRESSURE = {"z": "geopotential", "q": "specific_humidity", "u": "u_component_of_wind",
            "v": "v_component_of_wind", "t": "temperature", "w": "vertical_velocity"}
# ARCO has no relative humidity: computed from T, q and p as ECMWF's IFS does
# (saturation over water above 0 C, over ice below -23 C, quadratic blend between).
SINGLE = {"v10": "10m_v_component_of_wind", "u10": "10m_u_component_of_wind",
          "v100": "100m_v_component_of_wind", "u100": "100m_u_component_of_wind",
          "t2m": "2m_temperature", "tcc": "total_cloud_cover", "sp": "surface_pressure",
          "tp": "total_precipitation", "msl": "mean_sea_level_pressure"}
# our tier-2 bounds in CRA5's units (tp in mm), for comparison
TIER2 = {"v10": 0.1, "u10": 0.1, "v100": 0.1, "u100": 0.1, "t2m": 0.1, "tcc": 0.01,
         "sp": 10.0, "tp": 0.1, "msl": 10.0}


def rel_humidity(T, q, p_hpa):
    p = np.asarray(p_hpa, np.float64)[:, None, None] * 100.0
    T = T.astype(np.float64)
    es_w = 611.21 * np.exp(17.502 * (T - 273.16) / (T - 32.19))
    es_i = 611.21 * np.exp(22.587 * (T - 273.16) / (T + 0.7))
    a = np.clip((T - 250.16) / (273.16 - 250.16), 0, 1) ** 2
    es = a * es_w + (1 - a) * es_i
    e = q * p / (0.621981 + 0.378019 * q)
    return (100.0 * e / es).astype(np.float32)


def read_hour(ds, api, t):
    t = np.datetime64(t)
    lev = api.cfg.pressure_level
    got = {v: ds[PRESSURE[v]].sel(time=t, level=lev).values for v in PRESSURE}
    got["r"] = rel_humidity(got["t"], got["q"].astype(np.float64), lev)
    chans = []
    for v in api.cfg.vnames["pressure"]:
        chans.append(got[v])
    for v in api.cfg.vnames["single"]:
        a = ds[SINGLE[v]].sel(time=t).values[None]
        chans.append(a * 1000 if v == "tp" else a)
    x = np.concatenate(chans, 0).astype(np.float32)
    assert x.shape == (268, 721, 1440), x.shape
    return x


def stats(x, y, v, bound=None):
    m = np.isfinite(x)
    e = (y[m].astype(np.float64) - x[m].astype(np.float64))
    a = np.abs(e)
    r = dict(max_abs=float(a.max()), p99_abs=float(np.quantile(a, 0.99)), rmse=float(np.sqrt((e ** 2).mean())),
             mean_bias=float(e.mean()), share_over_tier2=float((a > (bound or TIER2[v])).mean()))
    if v == "tp":
        dry = x[m] <= 0
        r["dry_decoded_wet_0.1mm"] = float((y[m][dry] > 0.1).mean())
        r["negative_share"] = float((y[m] < 0).mean())
    if v == "tcc":
        r["outside_0_1_share"] = float(((y[m] < 0) | (y[m] > 1)).mean())
    return r


def main():
    out, times = sys.argv[1], sys.argv[2:]
    api = cra5_api()
    ds = xr.open_zarr(STORE, chunks=None, storage_options=dict(token="anon"))
    res = dict(model="cra5_268v_300k", hours={})
    for t in times:
        t0 = time.time()
        x = read_hour(ds, api, t)
        t1 = time.time()
        xt = torch.from_numpy(x).to(api.device)
        with torch.no_grad():
            enc = api.net.compress(api.normalization(xt).unsqueeze(0))
            torch.cuda.synchronize()
            t2 = time.time()
            nbytes = sum(len(s[0]) for s in enc["strings"]) + 12 + 4 * len(enc["strings"])
            strings, zshape = enc["strings"], enc["z_shape"]
            del enc, xt
            torch.cuda.empty_cache()             # the decoder needs the encoder's memory
            dec = api.net.decompress(strings, zshape)
            y = api.de_normalization(dec["x_hat"].squeeze(0)).float().cpu().numpy()
            torch.cuda.synchronize()
            t3 = time.time()
        ch = api.vname_to_channels
        h = dict(bytes=nbytes, bits_per_value_all_268=8 * nbytes / x.size,
                 read_s=round(t1 - t0, 1), encode_s=round(t2 - t1, 2), decode_s=round(t3 - t2, 2),
                 gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                 surface={v: stats(x[ch[v]], y[ch[v]], v) for v in SINGLE},
                 upper={k: stats(x[ch[k]], y[ch[k]], k, b) for k, b in (("t_850", 0.1), ("z_500", 10.0), ("u_250", 0.1), ("q_700", 1e-5))})
        res["hours"][t] = h
        del dec
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        print(t, json.dumps({k: h[k] for k in ("bytes", "encode_s", "decode_s", "gpu_peak_gb")}),
              {v: round(h["surface"][v]["max_abs"], 3) for v in SINGLE}, flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
