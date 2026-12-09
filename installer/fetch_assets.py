"""Download the pre-exported assets of the manifest from HuggingFace into the data folder of an installed copy.

Run by install.ps1 with the installed environment:
    app/.venv/Scripts/python.exe app/installer/fetch_assets.py --data-root <data folder>

snapshot_download with local_dir skips files that are already there and unchanged and resumes interrupted ones, so
running it again after a failure or an update only downloads what is missing or changed.
"""

import argparse
import shutil
import sys
from fnmatch import fnmatch
from pathlib import Path

from manifest import MANIFEST_PATH, Manifest, load_manifest

IR_FILES = ("openvino_model.xml", "openvino_language_model.xml")
GB = 1024**3
SPACE_MARGIN = GB  # on top of the files themselves: hf_xet's cache and room for Windows to keep working


def allow_patterns(manifest: Manifest) -> list[str]:
    return [f"{a.path}/*" if a.check else a.path for a in manifest.assets]


def _snapshot_download(**kwargs):
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def remote_files(manifest: Manifest) -> list[tuple[str, int]]:
    """(path, size in bytes) of every file in the manifest's HF repo at its pinned revision."""
    from huggingface_hub import HfApi

    tree = HfApi().list_repo_tree(manifest.hf_repo, revision=manifest.revision, recursive=True)
    return [(item.path, item.size) for item in tree if getattr(item, "size", None) is not None]  # folders: no size


def bytes_to_download(manifest: Manifest, data_root: Path, files: list[tuple[str, int]]) -> int:
    """Size of the manifest's files that are missing locally or differ in size (what snapshot_download will fetch)."""
    patterns = allow_patterns(manifest)
    total = 0
    for path, size in files:
        if not any(fnmatch(path, pattern) for pattern in patterns):  # the same matching as snapshot_download
            continue
        local = data_root / path
        if not (local.is_file() and local.stat().st_size == size):
            total += size
    return total


def check_free_space(needed: int, data_root: Path) -> None:
    free = shutil.disk_usage(data_root).free
    if needed + SPACE_MARGIN > free:
        raise SystemExit(
            f"Per scaricare modelli e documenti servono almeno {(needed + SPACE_MARGIN) / GB:.1f} GB liberi sul disco,"
            f" ce ne sono {free / GB:.1f}. Libera spazio e rilancia l'installazione."
        )


def fetch(manifest: Manifest, data_root: Path, download=_snapshot_download, list_files=remote_files) -> None:
    if not manifest.is_publishable:
        raise SystemExit(
            "Gli asset di questa versione non sono ancora stati pubblicati (manca la revisione nel manifest)."
        )
    # Before downloading, from what is actually missing: an update that brings a larger model or a new index needs
    # far more than install.ps1's minimum for updates.
    check_free_space(bytes_to_download(manifest, data_root, list_files(manifest)), data_root)
    download(
        repo_id=manifest.hf_repo,
        revision=manifest.revision,
        local_dir=data_root,
        allow_patterns=allow_patterns(manifest),
    )


def missing_files(manifest: Manifest, data_root: Path) -> list[str]:
    expected = [f"{a.path}/{a.check}" if a.check else a.path for a in manifest.assets]
    return [path for path in expected if not (data_root / path).is_file()]


MODEL_DIRS = ("model", "models", "reranker")  # SLMs, embedders, rerankers: one OpenVINO export per folder
INDEX_GLOB = "vectorstore_*"  # FAISS indexes, at the top of data_root


def prune_assets(manifest: Manifest, data_root: Path) -> list[Path]:
    """Delete the exported models (SLM, embedder, reranker) and the indexes that the manifest no longer lists.

    documents/, cache/ and .env are never touched: they may hold the user's own files.
    """
    keep = [(data_root / a.path).resolve() for a in manifest.assets]

    def kept(folder: Path) -> bool:  # listed, inside a listed folder, or holding one
        folder = folder.resolve()
        return any(folder == k or folder in k.parents or k in folder.parents for k in keep)

    candidates = [ir.parent for d in MODEL_DIRS for name in IR_FILES for ir in (data_root / d).rglob(name)]
    candidates += [p for p in data_root.glob(INDEX_GLOB) if p.is_dir()]
    removed = []
    for folder in sorted(set(candidates)):
        if folder.exists() and not kept(folder):
            shutil.rmtree(folder)
            removed.append(folder)
    return removed


def ensure_layout(data_root: Path) -> None:
    """Folders and files the installed copy expects; an existing .env is never overwritten."""
    for name in ("documents", "cache"):
        (data_root / name).mkdir(parents=True, exist_ok=True)
    (data_root / ".env").touch(exist_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download the MarineChat assets")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Keep the models and indexes the manifest no longer lists (the code that uses them is not replaced yet)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only check that every asset is there and prune (run after the swap, the download was done before it)",
    )
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    data_root = args.data_root.resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        print("Scarico modelli e documenti (può richiedere parecchi minuti)...", flush=True)
        fetch(manifest, data_root, download=_snapshot_download, list_files=remote_files)
    missing = missing_files(manifest, data_root)
    if missing:
        print("Download incompleto, rilancia l'installazione. Mancano:", *missing, sep="\n  ", file=sys.stderr)
        return 1
    ensure_layout(data_root)
    if args.no_prune:
        return 0
    for folder in prune_assets(manifest, data_root):
        print(f"Rimosso perché non più usato: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
