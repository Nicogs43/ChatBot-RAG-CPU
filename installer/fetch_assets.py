"""Download the pre-exported assets of the manifest from HuggingFace into the data folder of an installed copy.

Run by install.ps1 with the installed environment:
    app/.venv/Scripts/python.exe app/installer/fetch_assets.py --data-root <data folder>

snapshot_download with local_dir skips files that are already there and unchanged and resumes interrupted ones, so
running it again after a failure or an update only downloads what is missing or changed.
"""

import argparse
import shutil
import sys
from pathlib import Path

from manifest import MANIFEST_PATH, Manifest, load_manifest

IR_FILES = ("openvino_model.xml", "openvino_language_model.xml")


def allow_patterns(manifest: Manifest) -> list[str]:
    return [f"{a.path}/*" if a.check else a.path for a in manifest.assets]


def _snapshot_download(**kwargs):
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def fetch(manifest: Manifest, data_root: Path, download=_snapshot_download) -> None:
    if not manifest.is_publishable:
        raise SystemExit(
            "Gli asset di questa versione non sono ancora stati pubblicati (manca la revisione nel manifest)."
        )
    download(
        repo_id=manifest.hf_repo,
        revision=manifest.revision,
        local_dir=data_root,
        allow_patterns=allow_patterns(manifest),
    )


def missing_files(manifest: Manifest, data_root: Path) -> list[str]:
    expected = [f"{a.path}/{a.check}" if a.check else a.path for a in manifest.assets]
    return [path for path in expected if not (data_root / path).is_file()]


def prune_models(manifest: Manifest, data_root: Path) -> list[Path]:
    """Delete the exported models under data_root/model that the manifest no longer lists."""
    keep = (data_root / manifest.model_asset.path).resolve()
    removed = []
    for ir in sorted(p for name in IR_FILES for p in (data_root / "model").rglob(name)):
        folder = ir.parent
        if folder.resolve() != keep and folder.exists():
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
        help="Keep the models the manifest no longer lists (the code that uses them has not been replaced yet)",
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
        fetch(manifest, data_root, download=_snapshot_download)
    missing = missing_files(manifest, data_root)
    if missing:
        print("Download incompleto, rilancia l'installazione. Mancano:", *missing, sep="\n  ", file=sys.stderr)
        return 1
    ensure_layout(data_root)
    if args.no_prune:
        return 0
    for folder in prune_models(manifest, data_root):
        print(f"Rimosso il modello non più usato: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
