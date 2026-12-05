"""Write the app model card for one R1 bundle from the locked test summary (final.json of scripts/r1_report.py)."""
import argparse
import json
from pathlib import Path

CLASSES = {"benign": "benign", "DC": "ductal", "LC": "lobular", "MC": "mucinous", "PC": "papillary"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--label", required=True, help="locked label in final.json whose test numbers describe the app")
    p.add_argument("--arch", choices=("uni", "concat"), required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    final = json.loads(args.final.read_text())
    test = final[args.label]["test"]
    joint = args.arch == "concat"
    card = {
        "id": "uni2h-conch" if joint else "uni2h",
        "name": "UNI2-h + CONCH, LoRA-adapted (R1)" if joint else "UNI2-h, LoRA-adapted (R1)",
        "encoders": ["UNI2-h", "CONCH"] if joint else ["UNI2-h"],
        "summary": ("One photo in, one answer out. UNI2-h with low-rank adapters in its last 12 blocks"
                    + (" and frozen CONCH" if joint else "") + " feeds a two-step head: benign vs malignant, then"
                    " ductal / lobular / mucinous / papillary."),
        "architecture": [
            {"step": "Input", "detail": "Whole field cropped to 700:460, resized to 448x682; UNI2-h view 224x336"
                                         + ("; CONCH view centre 448x448" if joint else "")},
            {"step": "UNI2-h", "detail": "ViT-H/14, blocks 12-23 with rank-8 LoRA on qkv/proj/fc1/fc2; CLS + 8x12 pooled patch tokens"},
            *([{"step": "CONCH", "detail": "ViT-B/16 frozen; 512-d image vector + 7x7 pooled trunk tokens"}] if joint else []),
            {"step": "Head", "detail": "Global-context attention over patch tokens, concatenated with the vectors"},
            {"step": "Step 1", "detail": "P(malignant) >= 0.5 -> malignant, else benign"},
            {"step": "Step 2", "detail": "If malignant: argmax over ductal, lobular, mucinous, papillary"},
        ],
        "evaluation": {
            "protocol": "Lang et al. 2021 patient split (supplied ZIP), held-out 30% cut into 15% validation / 15% test",
            "unit": "photo", "splits": test["splits"],
            "five_category_accuracy": round(test["five"], 2), "binary_accuracy": round(test["binary"], 2),
            "macro_f1": round(test["macro_f1"], 4),
            "per_class_recall": {CLASSES[k]: round(test["recall_" + k], 2) for k in CLASSES},
            "sd_five_category": round(test["sd_five"], 2),
            "notes": [
                "Mean of 10 test splits for the recipe; each split refits the adapters and head on its 58 training patients and picks epoch 1 or 2 on its own validation patients.",
                f"This bundle is the split-0 model (epoch {args.epoch}, chosen on split-0 validation), single view, no test-time augmentation.",
                "Targets of 80% five-category and 95% binary were not reached.",
                "Related filename stems can cross train/test in the Lang splits.",
            ],
        },
        "limitations": [
            "Research use only. Not a medical device.",
            "Only 3 lobular, 7 mucinous and 4 papillary training patients; rare-subtype recall is low.",
            "BreakHis only; not validated on other scanners, stains or institutions.",
        ],
        "status": "ready",
    }
    args.out.write_text(json.dumps(card, indent=1))
    print(json.dumps(card["evaluation"], indent=1))


if __name__ == "__main__":
    main()
