import cv2
import numpy as np
from pathlib import Path

demo_dir = Path(__file__).resolve().parents[1]
results = demo_dir.parent / "Part3" / "results"
output = demo_dir / "outputs"
output.mkdir(exist_ok=True)

for clip_name in ("bmx-trees", "tennis"):
    img_path = results / clip_name / "comparison_0040.png"
    print(f"processing: {clip_name}...")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    col_w = w // 4
    row_h = h // 2
    border = 32

    rgb = img[0:row_h, 0:col_w][border:, :]
    a4_bgr = img[row_h:h, col_w:2 * col_w][border:, :]

    depth_gray = cv2.cvtColor(a4_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    depth_norm = (depth_gray - depth_gray.min()) / (depth_gray.max() - depth_gray.min() + 1e-8)
    depth_norm = np.power(depth_norm, 1.5)

    h, w = rgb.shape[:2]
    out_name = f"2.5D_demo_{clip_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output / out_name), fourcc, 30.0, (w, h))

    frames = 90  # 3 秒
    for i in range(frames):
        shift = int(20 * np.sin(2 * np.pi * i / frames))

        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x - shift * (1 - depth_norm)).astype(np.float32)
        map_y = y.astype(np.float32)

        frame = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        depth_vis = cv2.resize(a4_bgr, (w // 4, h // 4))
        frame[10:10 + h // 4, 10:10 + w // 4] = depth_vis

        cv2.putText(frame, f"2.5D Parallax - {clip_name}", (w // 4 + 20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        out.write(frame)

    out.release()
    print(f"saved as: {out_name}")

print("all done！")