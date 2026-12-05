"""Verify the licensed UNI2-h checkpoint and write a compact fp16 copy with a provenance record.

Only the 2-D+ `.weight` matrices are stored in fp16 (these are what CUDA autocast fed the matmuls when
the feature caches were made); norms, biases, layer scales and position/register tokens stay fp32.
The copy is ~1.4 GB instead of ~2.7 GB, for machines without room for the original. Private use only.

python app/api/tools/compact_uni.py --source pytorch_model.bin --output-dir DIR
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

UNI_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
COMPACT_NAME = "pytorch_model.fp16.safetensors"


def digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def compact(state):
    return {key: (value.half() if value.dim() >= 2 and key.endswith(".weight") else value.float()).contiguous()
            for key, value in state.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    source_sha = digest(args.source)
    if source_sha != UNI_SHA256:
        raise ValueError("The source is not the verified UNI2-h checkpoint")
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    small = compact(state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / COMPACT_NAME
    save_file(small, str(target), metadata={"source_sha256": source_sha, "format": "breakhis-app-compact-uni-v1"})
    halves = sorted(k for k, v in small.items() if v.dtype == torch.float16)
    provenance = {"format": "breakhis-app-compact-uni-v1", "source_sha256": source_sha,
                  "compact_sha256": digest(target), "fp16_tensors": len(halves), "fp32_tensors": len(small) - len(halves),
                  "rule": "fp16 for .weight tensors with >= 2 dimensions, fp32 otherwise",
                  "max_abs_rounding_error": max(float((state[k].float() - small[k].float()).abs().max()) for k in halves)}
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
