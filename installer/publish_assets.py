"""Upload the assets of the manifest to its HuggingFace repository and pin the manifest to the new commit.

For the developer, from the repository root (needs a HF token saved by `hf auth login`):
    uv run installer/publish_assets.py --dry-run   # list what would be uploaded
    uv run installer/publish_assets.py             # upload in one commit, write its hash into manifest.json

Every asset is taken from the same relative path in the repository, except documents/<name>, which comes from
samples/<name>.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

from manifest import Manifest, load_manifest, save_manifest

ROOT = Path(__file__).resolve().parent.parent
SKIPPED_DIRS = {"__pycache__", ".cache"}


def upload_plan(manifest: Manifest, source_root: Path) -> list[tuple[Path, str]]:
    plan = []
    for asset in manifest.assets:
        relative = Path(asset.path)
        if relative.parts[0] == "documents":
            relative = Path("samples", *relative.parts[1:])
        local = source_root / relative
        if not local.exists():
            raise SystemExit(f"Missing asset source: {local}")
        plan.append((local, asset.path))
    return plan


def _files(local: Path, path_in_repo: str):
    if local.is_file():
        yield local, path_in_repo
        return
    for file in sorted(local.rglob("*")):
        relative = file.relative_to(local)
        if file.is_file() and not SKIPPED_DIRS.intersection(relative.parts):
            yield file, f"{path_in_repo}/{relative.as_posix()}"


def stale_files(manifest: Manifest, uploaded: set[str], repo_files: list[str]) -> list[str]:
    """Repo files inside an asset folder that the new upload no longer has (e.g. after a re-export).

    fetch_assets downloads <folder>/*, so without deleting them every installed copy would keep downloading them.
    """
    folders = [f"{a.path}/" for a in manifest.assets if a.check]
    return sorted(f for f in repo_files if f.startswith(tuple(folders)) and f not in uploaded)


def publish(manifest: Manifest, source_root: Path, api) -> str:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    api.create_repo(manifest.hf_repo, exist_ok=True)
    files = [
        (file, in_repo)
        for local, path_in_repo in upload_plan(manifest, source_root)
        for file, in_repo in _files(local, path_in_repo)
    ]
    operations = [CommitOperationAdd(path_in_repo=in_repo, path_or_fileobj=str(file)) for file, in_repo in files]
    stale = stale_files(manifest, {in_repo for _, in_repo in files}, api.list_repo_files(manifest.hf_repo))
    operations += [CommitOperationDelete(path_in_repo=path) for path in stale]
    info = api.create_commit(manifest.hf_repo, operations, commit_message="Publish MarineChat installer assets")
    return info.oid


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Publish the MarineChat installer assets to HuggingFace")
    parser.add_argument("--dry-run", action="store_true", help="Only list the files that would be uploaded")
    args = parser.parse_args(argv)
    manifest = load_manifest()
    if args.dry_run:
        for local, path_in_repo in upload_plan(manifest, ROOT):
            files = list(_files(local, path_in_repo))
            size = sum(f.stat().st_size for f, _ in files) / 1e6
            print(f"{path_in_repo}: {len(files)} files, {size:.0f} MB (from {local})")
        return 0

    from huggingface_hub import HfApi

    sha = publish(manifest, ROOT, HfApi())
    save_manifest(dataclasses.replace(manifest, revision=sha))
    print(f"Published {manifest.hf_repo}@{sha}; manifest.json updated: commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
