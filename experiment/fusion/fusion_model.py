from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RGB_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "rgb_best_26s.pt"
THERMAL_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "Thermal_yolo26m.pt"

RGB_CROPPED_DIR = PROJECT_ROOT / "experiment" / "datasets" / "rgb_cropped" / "images" / "test"
THERMAL_DIR = PROJECT_ROOT / "experiment" / "datasets" / "thermal" / "images" / "test"

OUTPUT_DIR = PROJECT_ROOT / "experiment" / "outputs" / "late_fusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# width, height
RGB_CROPPED_SIZE = (1250, 1000)
THERMAL_SIZE = (640, 512)

RGB_IMGSZ = 1280
THERMAL_IMGSZ = 640

RGB_CONF = 0.25
THERMAL_CONF = 0.25

IOU_FUSION_THRESHOLD = 0.35

RGB_WEIGHT = 1.0
THERMAL_WEIGHT = 1.0

CLASS_NAMES = {
    0: "person"
}

# HELPER FUNCTIONS


def extract_frame_id(image_path):
    """
    Extract frame number from filename using the last underscore.
    Example:
        abc_def_000001.jpg -> 1
        thermal_xyz_001.jpg -> 1
    """

    stem = Path(image_path).stem
    frame_str = stem.split("_")[-1]

    return int(frame_str)


def build_frame_index(image_dir):
    """
    Build dictionary:
        frame_id -> image_path
    If duplicate frame ids exist, it keeps the first one and prints a warning.
    """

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


def map_boxes_between_sizes(detections, source_size, target_size):
    """
    Map boxes from one image size to another.

    source_size and target_size are both:
        (width, height)

    Example:
        source_size = (1250, 1000)
        target_size = (640, 512)
    """

    source_w, source_h = source_size
    target_w, target_h = target_size

    scale_x = target_w / source_w
    scale_y = target_h / source_h

    mapped = []

    for det in detections:
        x1, y1, x2, y2 = det["box"]

        new_box = [
            x1 * scale_x,
            y1 * scale_y,
            x2 * scale_x,
            y2 * scale_y
        ]

        new_det = det.copy()
        new_det["box"] = new_box
        mapped.append(new_det)

    return mapped


def clip_boxes(detections, image_size):
    """
    image_size: (width, height)
    """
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


def fuse_detections(rgb_dets, thermal_dets, iou_threshold=0.35):
    """
    Late fusion using weighted box averaging.
    Both RGB and thermal detections must already be in the same coordinate space.
    """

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

        # Confidence rule:
        # If both modalities agree, slightly boost confidence.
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


def draw_detections(image, detections):
    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        conf = det["conf"]
        cls_id = det["cls"]
        modalities = "+".join(det["modalities"])

        label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f} [{modalities}]"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    return image


def save_yolo_labels(detections, output_path, image_size):
    """
    Save fused detections in YOLO format.

    Since fusion is done in thermal/test coordinate space,
    labels are normalised using thermal image size.
    """

    w, h = image_size

    with open(output_path, "w") as f:
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            cls_id = det["cls"]
            conf = det["conf"]

            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            box_w = (x2 - x1) / w
            box_h = (y2 - y1) / h

            f.write(
                f"{cls_id} {x_center:.6f} {y_center:.6f} "
                f"{box_w:.6f} {box_h:.6f} {conf:.6f}\n"
            )


# MAIN LATE FUSION PIPELINE
def main():
    rgb_model = YOLO(str(RGB_MODEL_PATH))
    thermal_model = YOLO(str(THERMAL_MODEL_PATH))

    rgb_index = build_frame_index(RGB_CROPPED_DIR)
    thermal_index = build_frame_index(THERMAL_DIR)

    common_frame_ids = sorted(set(rgb_index.keys()) & set(thermal_index.keys()))

    print(f"RGB cropped frames found: {len(rgb_index)}")
    print(f"Thermal frames found: {len(thermal_index)}")
    print(f"Matched pairs found: {len(common_frame_ids)}")

    missing_thermal = sorted(set(rgb_index.keys()) - set(thermal_index.keys()))
    missing_rgb = sorted(set(thermal_index.keys()) - set(rgb_index.keys()))

    if missing_thermal:
        print(f"[WARNING] RGB cropped frames without thermal match: {len(missing_thermal)}")
        print("First few missing thermal:", missing_thermal[:10])

    if missing_rgb:
        print(f"[WARNING] Thermal frames without RGB cropped match: {len(missing_rgb)}")
        print("First few missing RGB:", missing_rgb[:10])

    for frame_id in common_frame_ids:
        rgb_path = rgb_index[frame_id]
        thermal_path = thermal_index[frame_id]

        print(f"\nProcessing frame {frame_id}:")
        print(f"  RGB cropped: {rgb_path.name}")
        print(f"  Thermal:     {thermal_path.name}")

        rgb_cropped = cv2.imread(str(rgb_path))
        thermal_img = cv2.imread(str(thermal_path))

        if rgb_cropped is None:
            print(f"[WARNING] Could not read RGB cropped image: {rgb_path}")
            continue

        if thermal_img is None:
            print(f"[WARNING] Could not read thermal image: {thermal_path}")
            continue

        # ----------------------------------------------------
        # Make sure RGB cropped is exactly 1250 x 1000
        # ----------------------------------------------------
        rgb_cropped = cv2.resize(
            rgb_cropped,
            RGB_CROPPED_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        # ----------------------------------------------------
        # Make sure thermal is exactly 640 x 512
        # ----------------------------------------------------
        thermal_resized = cv2.resize(
            thermal_img,
            THERMAL_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        # ----------------------------------------------------
        # RGB inference
        # Boxes returned in 1250 x 1000 RGB cropped space
        # ----------------------------------------------------
        rgb_dets = run_yolo(
            model=rgb_model,
            image=rgb_cropped,
            imgsz=RGB_IMGSZ,
            conf=RGB_CONF,
            modality="rgb"
        )

        # ----------------------------------------------------
        # Thermal inference
        # Boxes returned in 640 x 512 thermal space
        # ----------------------------------------------------
        thermal_dets = run_yolo(
            model=thermal_model,
            image=thermal_resized,
            imgsz=THERMAL_IMGSZ,
            conf=THERMAL_CONF,
            modality="thermal"
        )

        # ----------------------------------------------------
        # Map RGB detections into thermal coordinate space
        # ----------------------------------------------------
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

        # ----------------------------------------------------
        # Late fusion
        # Fuse in thermal coordinate space
        # ----------------------------------------------------
        fused_dets = fuse_detections(
            rgb_dets=rgb_dets_in_thermal_space,
            thermal_dets=thermal_dets,
            iou_threshold=IOU_FUSION_THRESHOLD
        )

        fused_dets = clip_boxes(
            fused_dets,
            image_size=THERMAL_SIZE
        )

        # ----------------------------------------------------
        # Save output visualisation on thermal image
        # fused_dets are already in thermal coordinate space
        # ----------------------------------------------------
        output_thermal = draw_detections(
            thermal_resized.copy(),
            fused_dets
        )

        output_thermal_path = OUTPUT_DIR / f"fused_thermal_frame_{frame_id:06d}.jpg"
        cv2.imwrite(str(output_thermal_path), output_thermal)

        # ----------------------------------------------------
        # Save output visualisation on RGB cropped image
        # Need to map fused boxes from thermal space back to RGB space
        # ----------------------------------------------------
        fused_dets_in_rgb_space = map_boxes_between_sizes(
            detections=fused_dets,
            source_size=THERMAL_SIZE,
            target_size=RGB_CROPPED_SIZE
        )

        fused_dets_in_rgb_space = clip_boxes(
            fused_dets_in_rgb_space,
            image_size=RGB_CROPPED_SIZE
        )

        output_rgb = draw_detections(
            rgb_cropped.copy(),
            fused_dets_in_rgb_space
        )

        output_rgb_path = OUTPUT_DIR / f"fused_rgb_frame_{frame_id:06d}.jpg"
        cv2.imwrite(str(output_rgb_path), output_rgb)

        # ----------------------------------------------------
        # Save fused labels in YOLO format
        # Save labels in thermal coordinate space
        # ----------------------------------------------------
        output_txt_path = OUTPUT_DIR / f"fused_frame_{frame_id:06d}.txt"

        save_yolo_labels(
            detections=fused_dets,
            output_path=output_txt_path,
            image_size=THERMAL_SIZE
        )

    print("\nLate fusion completed.")

if __name__ == "__main__":
    main()
