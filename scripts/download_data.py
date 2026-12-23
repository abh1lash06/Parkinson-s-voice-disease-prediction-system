"""Download public CC BY 4.0 datasets (IPVS via Hugging Face and Figshare 23849127).

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_IPVS_DIR = DATA_DIR / "raw" / "ipvs"
RAW_FIGSHARE_DIR = DATA_DIR / "raw" / "figshare"

IPVS_REPO_ID = "birgermoell/Italian_Parkinsons_Voice_and_Speech"
FIGSHARE_ARTICLE_ID = "23849127"


def download_ipvs() -> None:
    RAW_IPVS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[IPVS] Downloading {IPVS_REPO_ID} to {RAW_IPVS_DIR} ...")
    snapshot_download(
        repo_id=IPVS_REPO_ID,
        repo_type="dataset",
        local_dir=str(RAW_IPVS_DIR),
        allow_patterns=["**/VA1*.wav", "**/VA2*.wav", "**/B1*.wav", "**/B2*.wav", "README.md"],
    )
    wavs = list(RAW_IPVS_DIR.rglob("*.wav"))
    print(f"[IPVS] Done. Found {len(wavs)} .wav files.")


def download_figshare() -> None:
    RAW_FIGSHARE_DIR.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
    print(f"[Figshare] Fetching metadata from {api_url} ...")
    resp = requests.get(api_url, timeout=60)
    resp.raise_for_status()
    article = resp.json()

    files = article.get("files", [])
    print(f"[Figshare] Found {len(files)} files in article {FIGSHARE_ARTICLE_ID}.")
    for file_info in files:
        name = file_info["name"]
        dl_url = file_info["download_url"]
        dest = RAW_FIGSHARE_DIR / name
        if dest.exists() and dest.stat().st_size == file_info.get("size", -1):
            print(f"[Figshare] Already exists: {name}")
        else:
            print(f"[Figshare] Downloading {name} ...")
            with requests.get(dl_url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

        if dest.suffix.lower() == ".zip":
            extract_dir = RAW_FIGSHARE_DIR / dest.stem
            if not extract_dir.exists():
                print(f"[Figshare] Extracting {name} to {extract_dir} ...")
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(extract_dir)

    all_audio = [
        p
        for p in RAW_FIGSHARE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".ogg", ".m4a", ".flac"}
    ]
    print(f"[Figshare] Done. Found {len(all_audio)} audio files.")


def main() -> None:
    download_ipvs()
    download_figshare()
    print("[download_data] All downloads complete.")


if __name__ == "__main__":
    main()
