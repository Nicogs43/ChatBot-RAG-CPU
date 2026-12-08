"""The installer's asset manifest: which pre-exported assets an installed copy downloads, and from where.

installer/manifest.json travels with the code, so each release names exactly the assets it needs: a HuggingFace
repository pinned to a commit hash, the recommended model and the retrieval profile.
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("manifest.json")


@dataclass(frozen=True)
class Asset:
    path: str  # posix path relative to the data folder: a folder or a single file
    check: str | None  # file that must exist inside the folder after the download; None for a file


@dataclass(frozen=True)
class Manifest:
    hf_repo: str
    revision: str  # commit hash on the HF repo, never a branch
    model: str  # key of config.model_dict
    profile: str  # key of config.retrieval_profiles
    required_free_gb: int
    assets: tuple[Asset, ...]

    @property
    def is_publishable(self) -> bool:
        return re.fullmatch(r"[0-9a-f]{40}", self.revision) is not None

    @property
    def model_asset(self) -> Asset:
        (asset,) = [a for a in self.assets if a.path.startswith("model/")]
        return asset


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data["assets"] = tuple(Asset(**a) for a in data["assets"])
    return Manifest(**data)


def save_manifest(manifest: Manifest, path: Path = MANIFEST_PATH) -> None:
    Path(path).write_text(json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8")
