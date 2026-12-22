import os, time, sys
from huggingface_hub import hf_hub_download, list_repo_files

m5_dir = r"d:\谷歌\反重力\第五篇\data\m5"
os.makedirs(m5_dir, exist_ok=True)
print("Listing files in kashif/M5 ...", flush=True)
try:
    files = list_repo_files("kashif/M5", repo_type="dataset")
    print("Files:", files, flush=True)
except Exception as e:
    print("list_repo_files failed:", e, flush=True)
    sys.exit(1)

target = "sales_train_evaluation.csv" if "sales_train_evaluation.csv" in files else (
    "sales_train_validation.csv" if "sales_train_validation.csv" in files else files[0]
)
print(f"Downloading {target} ...", flush=True)
t0 = time.time()
p = hf_hub_download(repo_id="kashif/M5", filename=target, repo_type="dataset", local_dir=m5_dir)
print(f"DONE in {time.time()-t0:.1f}s -> {p} ({os.path.getsize(p)/1e6:.1f} MB)", flush=True)
