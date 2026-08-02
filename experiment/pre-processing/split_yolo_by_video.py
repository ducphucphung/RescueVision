#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Pair:
    source: str
    image: Path
    label: Path | None
    frame_index: int


def frame_index(path: Path) -> int:
    """Return the final integer in a filename stem, or 0 if none exists."""
    matches = re.findall(r"(\d+)", path.stem)
    return int(matches[-1]) if matches else 0


def collect_pairs(source_dir: Path) -> list[Pair]:
    labels = {p.stem: p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}
    pairs: list[Pair] = []

    for image in source_dir.iterdir():
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
            continue
        pairs.append(
            Pair(
                source=source_dir.name,
                image=image,
                label=labels.get(image.stem),
                frame_index=frame_index(image),
            )
        )

    return sorted(pairs, key=lambda p: (p.frame_index, p.image.name))


def reset_output_dirs(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def copy_pair(pair: Pair, output_dir: Path, split: str, missing_label: str) -> None:
    image_dst = output_dir / "images" / split / pair.image.name
    label_dst = output_dir / "labels" / split / f"{pair.image.stem}.txt"

    shutil.copy2(pair.image, image_dst)

    if pair.label is not None:
        shutil.copy2(pair.label, label_dst)
    elif missing_label == "empty":
        label_dst.write_text("")
    elif missing_label == "skip":
        image_dst.unlink()
    else:
        raise FileNotFoundError(f"Missing label for {pair.image}")


def split_pairs(pairs: list[Pair], train_ratio: float, gap: int) -> tuple[list[Pair], list[Pair]]:
    if not pairs:
        return [], []

    split_at = int(round(len(pairs) * train_ratio))
    split_at = min(max(split_at, 1), len(pairs) - 1) if len(pairs) > 1 else len(pairs)

    train_end = max(0, split_at - gap)
    val_start = min(len(pairs), split_at + gap)

    return pairs[:train_end], pairs[val_start:]


def count_objects(label: Path) -> int:
    if not label.exists():
        return 0
    return sum(1 for line in label.read_text().splitlines() if line.strip())


def write_yaml(output_dir: Path, names: list[str], include_test: bool) -> None:
    names_block = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(names))
    lines = [
        f"path: {output_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if include_test:
        lines.append("test: images/test")
    lines.extend(["", "names:", names_block, ""])
    (output_dir / "data.yaml").write_text("\n".join(lines))


def source_dirs(raw_root: Path, modality: str) -> list[Path]:
    modality_dir = raw_root / modality
    if not modality_dir.exists():
        raise FileNotFoundError(f"Missing modality directory: {modality_dir}")
    return sorted(p for p in modality_dir.iterdir() if p.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("raw_dataset"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--modality",
        default=None,
        help="Subfolder under raw-root, e.g. thermal or rgb. Defaults to all modality folders.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--gap", type=int, default=0, help="Frames to drop on both sides of each train/val boundary")
    parser.add_argument("--test-source", action="append", default=[], help="Source folder name to reserve fully for test")
    parser.add_argument("--names", nargs="+", default=["person"], help="YOLO class names")
    parser.add_argument(
        "--missing-label",
        choices=("empty", "skip", "error"),
        default="empty",
        help="What to do when an image has no matching .txt label",
    )
    args = parser.parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1")
    if args.gap < 0:
        raise ValueError("--gap must be >= 0")

    modalities = [args.modality] if args.modality else sorted(p.name for p in args.raw_root.iterdir() if p.is_dir())
    if not modalities:
        raise FileNotFoundError(f"No modality folders found under {args.raw_root}")

    for modality in modalities:
        output_dir = args.output or Path("dataset") / f"{modality}_80_20"
        if args.output and len(modalities) > 1:
            output_dir = args.output / modality
        reset_output_dirs(output_dir)

        totals = {
            "train": {"images": 0, "objects": 0},
            "val": {"images": 0, "objects": 0},
            "test": {"images": 0, "objects": 0},
        }

        print(f"raw:    {args.raw_root / modality}")
        print(f"output: {output_dir}")
        print()
        print("source,split,images,objects")

        for source_dir in source_dirs(args.raw_root, modality):
            pairs = collect_pairs(source_dir)
            if not pairs:
                continue

            if source_dir.name in set(args.test_source):
                split_map = {"test": pairs}
            else:
                train_pairs, val_pairs = split_pairs(pairs, args.train_ratio, args.gap)
                split_map = {"train": train_pairs, "val": val_pairs}

            for split, split_pairs_ in split_map.items():
                objects = 0
                for pair in split_pairs_:
                    copy_pair(pair, output_dir, split, args.missing_label)
                    label_path = output_dir / "labels" / split / f"{pair.image.stem}.txt"
                    objects += count_objects(label_path)

                totals[split]["images"] += len(split_pairs_)
                totals[split]["objects"] += objects
                print(f"{source_dir.name},{split},{len(split_pairs_)},{objects}")

        include_test = totals["test"]["images"] > 0
        write_yaml(output_dir, args.names, include_test)

        print()
        print("total,split,images,objects,obj_per_image")
        for split in ("train", "val", "test"):
            images = totals[split]["images"]
            objects = totals[split]["objects"]
            if images or split != "test":
                print(f"total,{split},{images},{objects},{objects / images if images else 0:.2f}")
        print()
        print(f"Wrote {output_dir / 'data.yaml'}")
        print()


if __name__ == "__main__":
    main()
