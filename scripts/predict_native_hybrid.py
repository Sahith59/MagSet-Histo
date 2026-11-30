"""Apply a trusted fitted BreakHis native H1 checkpoint to one or more unlabeled image files."""
import argparse
import json
from pathlib import Path

from magset.native_fields import FieldReaders
from magset.native_hybrid import NativeHybrid, output_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "uni-weights", "conch-weights"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    model = NativeHybrid.load(args.checkpoint)
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    names = iter(args.images)
    for batch in readers.encode_batches(args.images):
        for record in output_records(*model.predict(batch["uni"], batch["conch"])):
            print(json.dumps({"file": str(next(names)), "training_role": model.training["role"], **record}))


if __name__ == "__main__":
    main()
