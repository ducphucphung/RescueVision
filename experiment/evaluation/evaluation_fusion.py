from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RGB_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "rgb_best_26s.pt"
THERMAL_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "Thermal_yolo26m.pt"

RGB_CROPPED_DIR = PROJECT_ROOT / "experiment" / "datasets" / "rgb_cropped" / "images" / "test_merged"
THERMAL_IMG_DIR = PROJECT_ROOT / "experiment" / "datasets" / "thermal" / "images" / "test_merged"
THERMAL_LABEL_DIR = PROJECT_ROOT / "experiment" / "datasets" / "thermal" / "labels" / "test"

OUTPUT_DIR = PROJECT_ROOT / "experiment" / "outputs" / "late_fusion_eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RGB_CROPPED_SIZE = (1250, 1000)   # width, height
THERMAL_SIZE = (640, 512)         # width, height

RGB_IMGSZ = 1280
THERMAL_IMGSZ = 640

RGB_CONF = 0.25
THERMAL_CONF = 0.25

IOU_FUSION_THRESHOLD = 0.35
EVAL_CONF_THRESHOLD = 0.25

RGB_WEIGHT = 1.0
THERMAL_WEIGHT = 1.0

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)



def extract_frame_id(image_path):
    stem = Path(image_path).stem
    frame_str = stem.split("_")[-1]
    return int(frame_str)


def build_frame_index(image_dir):
    frame_index = {}

    image_paths = sorted(
        list(image_dir.rglob("*.jpg")) +
        list(image_dir.rglob("*.jpeg")) +
        list(image_dir.rglob("*.png"))
    )

    for path in image_paths:
        try:
            frame_id = extract_frame_id(path)
        except ValueError:
            print(f"[WARNING] Could not extract frame number from: {path.name}")
            continue

        if frame_id in frame_index:
            print(
                f"[WARNING] Duplicate frame id {frame_id}: "
                f"{frame_index[frame_id].name} and {path.name}. Keeping first."
            )
            continue

        frame_index[frame_id] = path

    return frame_index


def xywhn_to_xyxy(box, image_size):
    """
    Convert normalised YOLO xywh to pixel xyxy.
    box: [x_center, y_center, width, height]
    image_size: (width, height)
    """

    w, h = image_size
    x_c, y_c, bw, bh = box

    x1 = (x_c - bw / 2) * w
    y1 = (y_c - bh / 2) * h
    x2 = (x_c + bw / 2) * w
    y2 = (y_c + bh / 2) * h

    return [x1, y1, x2, y2]


def xyxy_to_xywhn(box, image_size):
    """
    Convert pixel xyxy to normalised YOLO xywh.
    """

    w, h = image_size
    x1, y1, x2, y2 = box

    x_c = ((x1 + x2) / 2) / w
    y_c = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    return [x_c, y_c, bw, bh]


def compute_iou(box1, box2):
    """
    box format: [x1, y1, x2, y2]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def map_boxes_between_sizes(detections, source_size, target_size):
    source_w, source_h = source_size
    target_w, target_h = target_size

    scale_x = target_w / source_w
    scale_y = target_h / source_h

    mapped = []

    for det in detections:
        x1, y1, x2, y2 = det["box"]

        new_det = det.copy()
        new_det["box"] = [
            x1 * scale_x,
            y1 * scale_y,
            x2 * scale_x,
            y2 * scale_y
        ]
        mapped.append(new_det)

    return mapped


def clip_boxes(detections, image_size):
    w, h = image_size
    clipped = []

    for det in detections:
        x1, y1, x2, y2 = det["box"]

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        new_det = det.copy()
        new_det["box"] = [x1, y1, x2, y2]
        clipped.append(new_det)

    return clipped



def find_label_for_image(image_path, label_dir):
    """
    Try to find the matching YOLO label file.

    First tries exact image stem.
    If not found, falls back to matching by frame id.
    """

    exact_label = label_dir / f"{image_path.stem}.txt"

    if exact_label.exists():
        return exact_label

    frame_id = extract_frame_id(image_path)

    for txt_path in label_dir.rglob("*.txt"):
        try:
            if extract_frame_id(txt_path) == frame_id:
                return txt_path
        except ValueError:
            continue

    return None


def load_ground_truth(label_path, image_size):
    """
    Ground truth YOLO format:
        class x_center y_center width height
    """

    gts = []

    if label_path is None or not label_path.exists():
        return gts

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            x_c, y_c, bw, bh = map(float, parts[1:5])

            box = xywhn_to_xyxy([x_c, y_c, bw, bh], image_size)

            gts.append({
                "cls": cls_id,
                "box": box
            })

    return gts



def run_yolo(model, image, imgsz, conf, modality):
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        verbose=False
    )[0]

    detections = []

    if results.boxes is None:
        return detections

    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)

    for box, score, cls_id in zip(boxes, confs, classes):
        detections.append({
            "box": box.tolist(),
            "conf": float(score),
            "cls": int(cls_id),
            "modality": modality
        })

    return detections


def fuse_detections(rgb_dets, thermal_dets, iou_threshold=0.35):
    all_dets = []

    for det in rgb_dets:
        new_det = det.copy()
        new_det["weight"] = RGB_WEIGHT
        all_dets.append(new_det)

    for det in thermal_dets:
        new_det = det.copy()
        new_det["weight"] = THERMAL_WEIGHT
        all_dets.append(new_det)

    all_dets = sorted(all_dets, key=lambda d: d["conf"], reverse=True)

    fused = []
    used = [False] * len(all_dets)

    for i, det in enumerate(all_dets):
        if used[i]:
            continue

        group = [det]
        used[i] = True

        for j in range(i + 1, len(all_dets)):
            if used[j]:
                continue

            other = all_dets[j]

            if det["cls"] != other["cls"]:
                continue

            iou = compute_iou(det["box"], other["box"])

            if iou >= iou_threshold:
                group.append(other)
                used[j] = True

        weighted_box = np.zeros(4)
        total_weight = 0.0
        confs = []
        modalities = []

        for item in group:
            item_weight = item["conf"] * item["weight"]
            weighted_box += np.array(item["box"]) * item_weight
            total_weight += item_weight
            confs.append(item["conf"])
            modalities.append(item["modality"])

        fused_box = weighted_box / total_weight

        if len(set(modalities)) > 1:
            fused_conf = min(1.0, max(confs) + 0.10)
        else:
            fused_conf = max(confs)

        fused.append({
            "box": fused_box.tolist(),
            "conf": fused_conf,
            "cls": det["cls"],
            "modalities": sorted(list(set(modalities)))
        })

    return fused


def run_fusion_for_pair(rgb_model, thermal_model, rgb_path, thermal_path):
    """
    Returns:
        fused_dets, timing dictionary
    """

    t0 = time.perf_counter()

    rgb_cropped = cv2.imread(str(rgb_path))
    thermal_img = cv2.imread(str(thermal_path))

    if rgb_cropped is None:
        raise ValueError(f"Could not read RGB image: {rgb_path}")

    if thermal_img is None:
        raise ValueError(f"Could not read thermal image: {thermal_path}")

    rgb_cropped = cv2.resize(
        rgb_cropped,
        RGB_CROPPED_SIZE,
        interpolation=cv2.INTER_LINEAR
    )

    thermal_resized = cv2.resize(
        thermal_img,
        THERMAL_SIZE,
        interpolation=cv2.INTER_LINEAR
    )

    t1 = time.perf_counter()

    rgb_dets = run_yolo(
        model=rgb_model,
        image=rgb_cropped,
        imgsz=RGB_IMGSZ,
        conf=RGB_CONF,
        modality="rgb"
    )

    thermal_dets = run_yolo(
        model=thermal_model,
        image=thermal_resized,
        imgsz=THERMAL_IMGSZ,
        conf=THERMAL_CONF,
        modality="thermal"
    )

    t2 = time.perf_counter()

    rgb_dets_in_thermal_space = map_boxes_between_sizes(
        detections=rgb_dets,
        source_size=RGB_CROPPED_SIZE,
        target_size=THERMAL_SIZE
    )

    rgb_dets_in_thermal_space = clip_boxes(
        rgb_dets_in_thermal_space,
        image_size=THERMAL_SIZE
    )

    thermal_dets = clip_boxes(
        thermal_dets,
        image_size=THERMAL_SIZE
    )

    fused_dets = fuse_detections(
        rgb_dets=rgb_dets_in_thermal_space,
        thermal_dets=thermal_dets,
        iou_threshold=IOU_FUSION_THRESHOLD
    )

    fused_dets = clip_boxes(
        fused_dets,
        image_size=THERMAL_SIZE
    )

    fused_dets = [
        det for det in fused_dets
        if det["conf"] >= EVAL_CONF_THRESHOLD
    ]

    t3 = time.perf_counter()

    timing = {
        "preprocess_ms": (t1 - t0) * 1000,
        "inference_ms": (t2 - t1) * 1000,
        "postprocess_ms": (t3 - t2) * 1000,
        "val_total_ms": (t3 - t0) * 1000
    }

    return fused_dets, timing


# ============================================================
# METRIC CALCULATION
# ============================================================

def match_predictions(preds, gts, iou_threshold):
    """
    Match predictions to ground truth for one image at one IoU threshold.
    Predictions should already be sorted by confidence.
    """

    matched_gt = set()
    tp = []
    fp = []

    for pred in preds:
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gts):
            if gt_idx in matched_gt:
                continue

            if pred["cls"] != gt["cls"]:
                continue

            iou = compute_iou(pred["box"], gt["box"])

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp.append(1)
            fp.append(0)
            matched_gt.add(best_gt_idx)
        else:
            tp.append(0)
            fp.append(1)

    return tp, fp


def compute_ap(recall, precision):
    """
    COCO-style area under precision-recall curve.
    """

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])

    return ap


def evaluate_dataset(all_predictions, all_ground_truths):
    """
    all_predictions:
        dict image_id -> list of prediction dictionaries

    all_ground_truths:
        dict image_id -> list of ground-truth dictionaries
    """

    total_gt = sum(len(v) for v in all_ground_truths.values())

    if total_gt == 0:
        raise ValueError("No ground-truth labels found. Check THERMAL_LABEL_DIR.")

    ap_values = []

    precision_50 = 0.0
    recall_50 = 0.0

    for iou_threshold in IOU_THRESHOLDS:
        records = []

        for image_id, preds in all_predictions.items():
            gts = all_ground_truths.get(image_id, [])

            preds_sorted = sorted(
                preds,
                key=lambda x: x["conf"],
                reverse=True
            )

            tp, fp = match_predictions(
                preds=preds_sorted,
                gts=gts,
                iou_threshold=iou_threshold
            )

            for pred, tp_value, fp_value in zip(preds_sorted, tp, fp):
                records.append({
                    "conf": pred["conf"],
                    "tp": tp_value,
                    "fp": fp_value
                })

        if len(records) == 0:
            ap_values.append(0.0)

            if abs(iou_threshold - 0.50) < 1e-9:
                precision_50 = 0.0
                recall_50 = 0.0

            continue

        records = sorted(records, key=lambda x: x["conf"], reverse=True)

        tp_cumsum = np.cumsum([r["tp"] for r in records])
        fp_cumsum = np.cumsum([r["fp"] for r in records])

        recall_curve = tp_cumsum / (total_gt + 1e-16)
        precision_curve = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)

        ap = compute_ap(recall_curve, precision_curve)
        ap_values.append(ap)

        if abs(iou_threshold - 0.50) < 1e-9:
            final_tp = tp_cumsum[-1]
            final_fp = fp_cumsum[-1]
            final_fn = total_gt - final_tp

            precision_50 = final_tp / (final_tp + final_fp + 1e-16)
            recall_50 = final_tp / (final_tp + final_fn + 1e-16)

    map50 = ap_values[0]
    map5095 = float(np.mean(ap_values))

    return {
        "precision": float(precision_50),
        "recall": float(recall_50),
        "map50": float(map50),
        "map50_95": float(map5095)
    }




def main():
    print("Loading models...")
    rgb_model = YOLO(str(RGB_MODEL_PATH))
    thermal_model = YOLO(str(THERMAL_MODEL_PATH))

    rgb_index = build_frame_index(RGB_CROPPED_DIR)
    thermal_index = build_frame_index(THERMAL_IMG_DIR)

    common_frame_ids = sorted(set(rgb_index.keys()) & set(thermal_index.keys()))

    print(f"RGB cropped frames found: {len(rgb_index)}")
    print(f"Thermal frames found: {len(thermal_index)}")
    print(f"Matched pairs found: {len(common_frame_ids)}")

    if len(common_frame_ids) == 0:
        raise ValueError("No matched RGB/thermal frame pairs found.")

    all_predictions = {}
    all_ground_truths = {}

    timing_records = []

    for frame_id in common_frame_ids:
        rgb_path = rgb_index[frame_id]
        thermal_path = thermal_index[frame_id]

        label_path = find_label_for_image(
            image_path=thermal_path,
            label_dir=THERMAL_LABEL_DIR
        )

        gts = load_ground_truth(
            label_path=label_path,
            image_size=THERMAL_SIZE
        )

        try:
            preds, timing = run_fusion_for_pair(
                rgb_model=rgb_model,
                thermal_model=thermal_model,
                rgb_path=rgb_path,
                thermal_path=thermal_path
            )
        except Exception as e:
            print(f"[WARNING] Skipping frame {frame_id}: {e}")
            continue

        image_id = str(frame_id)

        all_predictions[image_id] = preds
        all_ground_truths[image_id] = gts

        timing_records.append(timing)

        print(
            f"Frame {frame_id}: "
            f"GT={len(gts)}, Pred={len(preds)}, "
            f"total={timing['val_total_ms']:.2f} ms"
        )

    metrics = evaluate_dataset(
        all_predictions=all_predictions,
        all_ground_truths=all_ground_truths
    )

    timing_df = pd.DataFrame(timing_records)

    preprocess_ms = timing_df["preprocess_ms"].mean()
    inference_ms = timing_df["inference_ms"].mean()
    postprocess_ms = timing_df["postprocess_ms"].mean()
    val_total_ms = timing_df["val_total_ms"].mean()

    inference_fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0
    val_pipeline_fps = 1000.0 / val_total_ms if val_total_ms > 0 else 0.0

    result = {
        "test_folder": "all_test_folders",
        "image_size": THERMAL_IMGSZ,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "preprocess_ms": preprocess_ms,
        "inference_ms": inference_ms,
        "postprocess_ms": postprocess_ms,
        "val_total_ms": val_total_ms,
        "inference_fps": inference_fps,
        "val_pipeline_fps": val_pipeline_fps,
    }

    result_df = pd.DataFrame([result])

    output_csv = OUTPUT_DIR / "fusion_test_results.csv"
    result_df.to_csv(output_csv, index=False)

    print("\nOverall fusion test results:")
    print(result_df.to_string(index=False))

    print(f"\nSaved results to: {output_csv}")


if __name__ == "__main__":
    main()
