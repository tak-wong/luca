"""Download the third-party models used by LUCA into ``<data root>/models/``.

Run once after ``uv sync`` (``codes/bootstrap.sh`` does it)::

    uv run --project codes python codes/scripts/fetch_models.py
    uv run --project codes python codes/scripts/fetch_models.py --only raft     # one model
    uv run --project codes python codes/scripts/fetch_models.py --check         # verify only

What it fetches (pinned versions; licences in THIRD_PARTY_NOTICES.md):

- ``dictr``: git clone of https://github.com/vincentjzy/dictr at a fixed commit; the
  checkpoints are part of that repository.
- ``raft``: two torchvision RAFT-large checkpoints from download.pytorch.org.
- ``sea-raft``: git clone of https://github.com/princeton-vl/SEA-RAFT at a fixed commit, plus the
  Spring S and M checkpoints from Hugging Face (``MemorySlices/...``). Hugging Face stores them as
  safetensors; they are converted to the ``.pth`` files that ``rficlib.searaft`` loads. The
  original ``.pth`` files from the Google Drive folder in the SEA-RAFT README can be put in
  ``models/sea-raft/models/`` instead; they match the checksums exactly.

Every file is checked against ``datasets/models/SHA256SUMS.sha256``. Converted SEA-RAFT files
differ byte-wise from the Google Drive originals, so they are checked by loading them strictly
into the network instead. Nothing is overwritten that already passes the check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

from rficlib.paths import REPO_ROOT, data_root

DICTR = ("https://github.com/vincentjzy/dictr", "e89606ec215cd58be2a61b6d5a3af66f786d2f48")
SEARAFT = ("https://github.com/princeton-vl/SEA-RAFT", "9137517ba24e628442aec097d3afe71d03503b75")
RAFT_URL = "https://download.pytorch.org/models/{}"
RAFT_FILES = ("raft_large_C_T_SKHT_V2-ff5fadd5.pth", "raft_large_C_T_V2-1bb1363a.pth")
SEARAFT_HF = {
    "models/Tartan-C-T-TSKH-spring540x960-S.pth": "MemorySlices/Tartan-C-T-TSKH-spring540x960-S",
    "models/Tartan-C-T-TSKH-spring540x960-M.pth": "MemorySlices/Tartan-C-T-TSKH-spring540x960-M",
}
SUMS = REPO_ROOT / "datasets" / "models" / "SHA256SUMS.sha256"
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
}  # fmt: skip


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sums() -> dict[str, str]:
    """Return ``{path relative to models/: sha256}`` from ``SHA256SUMS.sha256``."""
    sums = {}
    for line in SUMS.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*").strip()] = digest
    return sums


def git_clone(url: str, commit: str, dest: Path) -> None:
    if not (dest / ".git").is_dir():
        if dest.exists() and any(dest.iterdir()):
            sys.exit(f"{dest} exists and is not a git clone; move it away first.")
        subprocess.run(["git", "clone", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "--quiet", "origin", commit], check=False)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    print(f"{dest.name}: {url} at {commit[:10]}")


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)
    tmp.replace(dest)


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read a safetensors file with NumPy and PyTorch only (the format is a JSON header + bytes)."""
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])
    body = memoryview(raw)[8 + n :]
    state = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        buf = np.frombuffer(body[start:end], dtype=np.uint8).copy()
        tensor = torch.from_numpy(buf).view(_DTYPES[info["dtype"]])
        state[name] = tensor.reshape(info["shape"])
    return state


def fetch_searaft_weights(repo: Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files

    for rel, repo_id in SEARAFT_HF.items():
        dest = repo / rel
        if dest.is_file():
            continue
        files = list_repo_files(repo_id)
        name = next((f for f in files if f.endswith(".safetensors")), None)
        if name is None:
            sys.exit(f"{repo_id}: no safetensors file ({files}); use the Google Drive files.")
        source = Path(hf_hub_download(repo_id, name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(read_safetensors(source), dest)
        print(f"sea-raft: {repo_id}/{name} -> {rel} (converted)")


def check(root: Path, only: set[str]) -> bool:
    """Compare every staged file with its checksum; load converted SEA-RAFT files strictly."""
    ok = True
    for rel, digest in expected_sums().items():
        model = rel.split("/", 1)[0]
        if model not in only:
            continue
        path = root / rel
        if not path.is_file():
            print(f"MISSING  {rel}")
            ok = False
        elif sha256(path) == digest:
            print(f"ok       {rel}")
        elif model == "sea-raft" and rel.split("/", 1)[1] in SEARAFT_HF:
            from rficlib.searaft import load_searaft

            key = "spring-" + rel[-5]  # ...-S.pth / ...-M.pth
            try:
                load_searaft(key, repo=root / "sea-raft", device="cpu")
                print(f"ok       {rel} (converted from Hugging Face; loads strictly)")
            except Exception as err:
                print(f"BAD      {rel}: {err}")
                ok = False
        else:
            print(f"BAD      {rel}: checksum differs")
            ok = False
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--only", nargs="+", choices=["dictr", "raft", "sea-raft"],
                   default=["dictr", "raft", "sea-raft"])  # fmt: skip
    p.add_argument("--check", action="store_true", help="verify the staged files, fetch nothing")
    args = p.parse_args(argv)
    only = set(args.only)
    root = data_root() / "models"
    print(f"models folder: {root}")
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
        if "dictr" in only:
            git_clone(*DICTR, root / "dictr")
        if "raft" in only:
            for name in RAFT_FILES:
                if not (root / "raft" / name).is_file():
                    download(RAFT_URL.format(name), root / "raft" / name)
        if "sea-raft" in only:
            git_clone(*SEARAFT, root / "sea-raft")
            fetch_searaft_weights(root / "sea-raft")
    ok = check(root, only)
    print("all models verified" if ok else "some models are missing or wrong (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
