from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
root_dir = PROJECT_ROOT / "datasets" / "WiSARDv1"

fps = 30
image_exts = {".jpg", ".jpeg", ".png"}

for frame_folder in root_dir.iterdir():
    print(f"Processing: {frame_folder.name}")

    images = sorted([
        p for p in frame_folder.iterdir()
        if p.suffix.lower() in image_exts
    ])

    if len(images) == 0:
        print(f"Skipped {frame_folder.name}: no images found")
        continue

    first_frame = cv2.imread(str(images[0]))
    if first_frame is None:
        print(f"Skipped {frame_folder.name}: cannot read first image")
        continue

    height, width, _ = first_frame.shape

    output_dir = PROJECT_ROOT / "experiment" / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / (frame_folder.name + ".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    video = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height)
    )

    for img_path in images:
        frame = cv2.imread(str(img_path))

        if frame is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        video.write(frame)

    video.release()

    print(f"Saved video to: {output_video}")
