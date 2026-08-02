import cv2
from pathlib import Path

RGB_IMAGE_INPUT_DIR = Path("")
RGB_LABEL_INPUT_DIR = Path("")

RGB_IMAGE_OUTPUT_DIR = Path("")
RGB_LABEL_OUTPUT_DIR = Path("")

# Your selected crop setting
CROP_WIDTH = 1250
CROP_HEIGHT = 1000
SHIFT_X = 12
SHIFT_Y = 18

IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png"]

RGB_IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RGB_LABEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_crop_coordinates(img_w, img_h):
    """
    Calculate centre crop coordinates with optional shift.
    """
    if CROP_WIDTH > img_w or CROP_HEIGHT > img_h:
        raise ValueError(
            f"Crop size {CROP_WIDTH}x{CROP_HEIGHT} is larger than "
            f"image size {img_w}x{img_h}."
        )

    x_start = (img_w - CROP_WIDTH) // 2 + SHIFT_X
    y_start = (img_h - CROP_HEIGHT) // 2 + SHIFT_Y

    # Keep crop inside image boundaries
    x_start = max(0, min(x_start, img_w - CROP_WIDTH))
    y_start = max(0, min(y_start, img_h - CROP_HEIGHT))

    x_end = x_start + CROP_WIDTH
    y_end = y_start + CROP_HEIGHT

    return x_start, y_start, x_end, y_end


def convert_label_after_crop(label_path, output_label_path, img_w, img_h, x_start, y_start):
    """
    Convert YOLO labels after cropping.

    Original YOLO format:
    class_id x_center y_center width height

    All coordinates are normalised relative to original image.
    Output coordinates are normalised relative to cropped image.
    """
    new_lines = []

    if not label_path.exists():
        # Create empty label file if no label exists
        output_label_path.write_text("")
        return

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            print(f"Skipping invalid label line in {label_path}: {line}")
            continue

        cls_id, x_c, y_c, box_w, box_h = parts

        x_c = float(x_c)
        y_c = float(y_c)
        box_w = float(box_w)
        box_h = float(box_h)

        # Convert YOLO normalised coordinates to original pixel xyxy
        x_center_px = x_c * img_w
        y_center_px = y_c * img_h
        box_w_px = box_w * img_w
        box_h_px = box_h * img_h

        x1 = x_center_px - box_w_px / 2
        y1 = y_center_px - box_h_px / 2
        x2 = x_center_px + box_w_px / 2
        y2 = y_center_px + box_h_px / 2

        # Shift box into cropped-image coordinate system
        x1_new = x1 - x_start
        y1_new = y1 - y_start
        x2_new = x2 - x_start
        y2_new = y2 - y_start

        # Clip box to crop boundary
        x1_new = max(0, min(CROP_WIDTH, x1_new))
        y1_new = max(0, min(CROP_HEIGHT, y1_new))
        x2_new = max(0, min(CROP_WIDTH, x2_new))
        y2_new = max(0, min(CROP_HEIGHT, y2_new))

        new_box_w = x2_new - x1_new
        new_box_h = y2_new - y1_new

        # Remove boxes fully outside the crop or too tiny after clipping
        if new_box_w <= 1 or new_box_h <= 1:
            continue

        # Convert cropped pixel xyxy back to YOLO normalised format
        new_x_center = ((x1_new + x2_new) / 2) / CROP_WIDTH
        new_y_center = ((y1_new + y2_new) / 2) / CROP_HEIGHT
        new_w = new_box_w / CROP_WIDTH
        new_h = new_box_h / CROP_HEIGHT

        new_lines.append(
            f"{cls_id} "
            f"{new_x_center:.6f} "
            f"{new_y_center:.6f} "
            f"{new_w:.6f} "
            f"{new_h:.6f}\n"
        )

    with open(output_label_path, "w") as f:
        f.writelines(new_lines)


def main():
    image_paths = []

    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(RGB_IMAGE_INPUT_DIR.glob(ext))

    image_paths = sorted(image_paths)

    print(f"Found {len(image_paths)} RGB test images.")

    for img_path in image_paths:
        img = cv2.imread(str(img_path))

        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        img_h, img_w = img.shape[:2]

        x_start, y_start, x_end, y_end = get_crop_coordinates(img_w, img_h)

        cropped_img = img[y_start:y_end, x_start:x_end]

        output_img_path = RGB_IMAGE_OUTPUT_DIR / img_path.name
        cv2.imwrite(str(output_img_path), cropped_img)

        label_path = RGB_LABEL_INPUT_DIR / f"{img_path.stem}.txt"
        output_label_path = RGB_LABEL_OUTPUT_DIR / f"{img_path.stem}.txt"

        convert_label_after_crop(
            label_path=label_path,
            output_label_path=output_label_path,
            img_w=img_w,
            img_h=img_h,
            x_start=x_start,
            y_start=y_start
        )

        print(
            f"Processed {img_path.name}: "
            f"original={img_w}x{img_h}, "
            f"crop={CROP_WIDTH}x{CROP_HEIGHT}, "
            f"x={x_start}:{x_end}, "
            f"y={y_start}:{y_end}"
        )


if __name__ == "__main__":
    main()