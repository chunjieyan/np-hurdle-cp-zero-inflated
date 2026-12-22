"""Download Phase 2 public zero-inflated datasets via HuggingFace Hub (no auth).

1. Monash-University/monash_tsf: data/solar_10_minutes_dataset.zip (4.6 MB)
2. Monash-University/monash_tsf: data/weather_dataset.zip (38.8 MB)
3. attik/Online-Retail-II-UCI: online_retail_II.csv (94.9 MB)
"""
from __future__ import annotations
import os
import shutil
import time
import zipfile
from huggingface_hub import hf_hub_download

ROOT = r"d:\谷歌\反重力\第五篇"
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def fetch_monash_zip(filename: str, out_subdir: str) -> str:
    dest_dir = os.path.join(DATA_DIR, out_subdir)
    os.makedirs(dest_dir, exist_ok=True)
    existing = [fn for _, _, fs in os.walk(dest_dir) for fn in fs if fn.endswith(".tsf")]
    if existing:
        print(f"  Exists .tsf in {out_subdir}: {existing}", flush=True)
        return dest_dir

    t0 = time.time()
    print(f"Downloading Monash-University/monash_tsf data/{filename} ...", flush=True)
    zpath = hf_hub_download(
        repo_id="Monash-University/monash_tsf",
        filename=f"data/{filename}",
        repo_type="dataset",
        local_dir=DATA_DIR,
    )
    print(f"  Downloaded {zpath} ({os.path.getsize(zpath)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dest_dir)
    existing = [fn for _, _, fs in os.walk(dest_dir) for fn in fs if fn.endswith(".tsf")]
    print(f"  Extracted .tsf in {out_subdir}: {existing}", flush=True)
    return dest_dir


def fetch_online_retail():
    out_dir = os.path.join(DATA_DIR, "online_retail_ii")
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, "online_retail_II.csv")
    if os.path.exists(target) and os.path.getsize(target) > 50_000_000:
        print(f"  Exists: {target} ({os.path.getsize(target)/1e6:.2f} MB)", flush=True)
        return target
    t0 = time.time()
    print("Downloading attik/Online-Retail-II-UCI online_retail_II.csv ...", flush=True)
    p = hf_hub_download(
        repo_id="attik/Online-Retail-II-UCI",
        filename="online_retail_II.csv",
        repo_type="dataset",
        local_dir=out_dir,
    )
    print(f"  DONE in {time.time()-t0:.1f}s -> {p} ({os.path.getsize(p)/1e6:.2f} MB)", flush=True)
    return p


if __name__ == "__main__":
    probe_dir = os.path.join(DATA_DIR, "hf_probe")
    if os.path.isdir(probe_dir):
        shutil.rmtree(probe_dir, ignore_errors=True)
    fetch_monash_zip("solar_10_minutes_dataset.zip", "solar")
    fetch_monash_zip("weather_dataset.zip", "weather")
    fetch_online_retail()
    print("ALL PHASE 2 DOWNLOADS COMPLETE.", flush=True)
