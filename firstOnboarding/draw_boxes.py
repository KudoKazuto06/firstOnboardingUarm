import os
import cv2
import numpy as np

IMG_DIR = "_train/images"
LABEL_DIR = "_train/labels"
OUT_DIR = "visualized_raw"
os.makedirs(OUT_DIR, exist_ok=True)

def draw_for_image(img_path, label_path, out_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ cannot read image {img_path}")
        return
    H, W = img.shape[:2]

    with open(label_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    for line in lines:
        parts = line.split()
        cls = int(parts[0])
        coords = list(map(float, parts[1:]))

        # Convert normalized to pixel coords
        points = [(int(x*W), int(y*H)) for x,y in zip(coords[0::2], coords[1::2])]

        # Draw polygon
        if len(points) >= 2:
            pts = cv2.convexHull(cv2.UMat(np.array(points)))
            cv2.polylines(img, [pts.get()], isClosed=True, color=(0,255,0), thickness=2)

        # Draw individual points
        for (px, py) in points:
            cv2.circle(img, (px, py), 4, (0,0,255), -1)

        # Label with class id
        if points:
            cv2.putText(img, f"cls {cls}", (points[0][0], points[0][1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, img)

def main():
    import numpy as np
    for img_file in sorted(os.listdir(IMG_DIR)):
        if not img_file.lower().endswith((".jpg",".jpeg",".png")):
            continue
        img_path = os.path.join(IMG_DIR, img_file)
        label_path = os.path.join(LABEL_DIR, os.path.splitext(img_file)[0] + ".txt")
        out_path = os.path.join(OUT_DIR, img_file)
        if os.path.exists(label_path):
            draw_for_image(img_path, label_path, out_path)
        else:
            cv2.imwrite(out_path, cv2.imread(img_path))

    print("✅ Visualization complete! Check:", OUT_DIR)

if __name__ == "__main__":
    main()
