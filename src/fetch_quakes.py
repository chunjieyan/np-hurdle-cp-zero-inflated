"""Download real global daily earthquake count series from official USGS FDSNWS API (CSV).

Bins M >= 4.0 global earthquakes (2015-2022, 8 years, T=2922 days) into 10x10 deg
tectonic grid cells, keeping active seismic cells with >= 25 active days in first 70%.
Produces genuine Hawkes-like intermittent count bursts with long zero streaks!
Saves data/quakes/quakes_daily.npz.
"""
from __future__ import annotations
import io
import os
import time
import urllib.request
import numpy as np
import pandas as pd

OUT_DIR = r"d:\谷歌\反重力\第五篇\data\quakes"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ = os.path.join(OUT_DIR, "quakes_daily.npz")


def fetch_year(year: int, min_mag: float = 4.0) -> pd.DataFrame:
    url = (
        f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
        f"&starttime={year}-01-01&endtime={year}-12-31&minmagnitude={min_mag}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(raw), usecols=["time", "latitude", "longitude", "mag"])
    return df


def main():
    if os.path.exists(OUT_NPZ):
        d = np.load(OUT_NPZ)
        print("Exists:", d["Y"].shape, "zero_rate:", (d["Y"] == 0).mean())
        return
    t0 = time.time()
    parts = []
    for yr in range(2015, 2023):
        for att in range(3):
            try:
                p = fetch_year(yr, min_mag=4.0)
                parts.append(p)
                print(f"  Year {yr}: {len(p)} M>=4.0 events", flush=True)
                break
            except Exception as e:
                print(f"  Year {yr} retry {att}: {e}", flush=True)
                time.sleep(2.5)
    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.floor("D")
    # Bin into 10x10 degree tectonic cells
    df["lat_bin"] = (np.floor(df["latitude"] / 10.0) * 10).astype(int)
    df["lon_bin"] = (np.floor(df["longitude"] / 10.0) * 10).astype(int)
    df["cell"] = df["lat_bin"].astype(str) + "_" + df["lon_bin"].astype(str)

    all_days = pd.date_range("2015-01-01", "2022-12-31", freq="D")
    grp = df.groupby(["cell", "day"]).size().unstack(fill_value=0)
    grp = grp.reindex(columns=all_days, fill_value=0)
    Y_all = grp.to_numpy(dtype=np.float32)

    t_obs = int(0.7 * Y_all.shape[1])
    pos_cnt = (Y_all[:, :t_obs] > 0).sum(axis=1)
    keep = pos_cnt >= 25
    Y = Y_all[keep]
    cells = grp.index[keep].to_numpy()
    np.savez_compressed(OUT_NPZ, Y=Y, cells=cells, dates=all_days.strftime("%Y-%m-%d").to_numpy())
    zrs = (Y[:, :t_obs] == 0).mean(axis=1)
    bins = np.histogram(zrs, bins=[0.0, 0.3, 0.6, 0.8, 0.9, 1.01])[0]
    print(f"USGSQuakes DONE in {time.time()-t0:.1f}s -> shape={Y.shape}, zero_rate={(Y==0).mean():.3f}, "
          f"max={Y.max():.0f}, pi0_bins={bins.tolist()}", flush=True)


if __name__ == "__main__":
    main()
