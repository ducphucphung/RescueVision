from ultralytics import YOLO
from pathlib import Path
import argparse
import pandas as pd

def evaluate_accuracy(model: YOLO, data_yaml: Path, imgsz: int):
    results = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=1,
        verbose=False,
        plots=True
    )

    preprocess_ms = results.speed.get("preprocess", 0)
    inference_ms = results.speed.get("inference", 0)
    postprocess_ms = results.speed.get("postprocess", 0)

    total_pipeline_ms = preprocess_ms + inference_ms + postprocess_ms

    return {
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),

        "preprocess_ms": preprocess_ms,
        "inference_ms": inference_ms,
        "postprocess_ms": postprocess_ms,
        "val_total_ms": total_pipeline_ms,

        "inference_fps": 1000 / inference_ms if inference_ms > 0 else None,
        "val_pipeline_fps": 1000 / total_pipeline_ms if total_pipeline_ms > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained YOLO model, e.g. best.pt"
    )

    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Dataset root folder, e.g. experiment/datasets/rgb"
    )

    parser.add_argument(
        "--test_images",
        type=str,
        default="images/val",
        help="Path to test images folder relative to dataset_root"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        required=True,
        help="Image size, e.g. 1280 for RGB or 640 for thermal"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.csv",
        help="Output CSV file"
    )

    args = parser.parse_args()

    model_path = Path(args.model)
    dataset_root = Path(args.dataset_root)
    test_images_root = dataset_root / args.test_images
    data_yaml = dataset_root / "data.yaml"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    if not test_images_root.exists():
        raise FileNotFoundError(f"Test images folder not found: {test_images_root}")

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(str(model_path))

    print("\nEvaluating full RGB test set...")
    print(f"Dataset YAML: {data_yaml}")
    print(f"Test images root: {test_images_root}")

    result = evaluate_accuracy(
        model=model,
        data_yaml=data_yaml,
        imgsz=args.imgsz
    )

    result = {
        "test_folder": "all_test_folders",
        "image_size": args.imgsz,
        **result
    }

    df = pd.DataFrame([result])
    df.to_csv(args.output, index=False)

    print("\nOverall validation results:")
    print(df)

    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
