"""Export an embedding model to OpenVINO IR in models/<vendor>/<name>.

uv run python download_embedding_model.py                                   # BAAI/bge-small-en-v1.5, fp32
uv run python download_embedding_model.py BAAI/bge-m3 --weight-format int8  # the hybrid_m3 profile's embedder
"""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Export an embedding model to OpenVINO IR")
parser.add_argument("model_id", nargs="?", default="BAAI/bge-small-en-v1.5", help="Hugging Face id (vendor/name)")
parser.add_argument(
    "--weight-format",
    choices=("fp32", "fp16", "int8"),
    default="fp32",
    help="Weight precision of the export (default fp32, as the original bge-small export)",
)
args = parser.parse_args()

path_to_model = ROOT / "models" / args.model_id
print(path_to_model)

subprocess.run(
    [
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        args.model_id,
        "--task",
        "feature-extraction",
        "--weight-format",
        args.weight_format,
        str(path_to_model),
    ],
    check=True,
)
