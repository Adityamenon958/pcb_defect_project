# scripts/verify_labels.py
import os
import random
import cv2

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)))
IMAGES_VAL = os.path.join(PROJECT_ROOT, "data", "images", "val")
LABELS_VAL = os.path.join(PROJECT_ROOT, "data", "labels", "val")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "verify")
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

os.makedirs(OUT_DIR, exist_ok=True)

def find_image_for_label(label_basename):
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        path = os.path.join(IMAGES_VAL, label_basename + ext)
        if os.path.isfile(path):
            return path
    return None

label_files = [f for f in os.listdir(LABELS_VAL) if f.endswith(".txt")]
if not label_files:
    print("No label files found in", LABELS_VAL)
    raise SystemExit(1)

# choose up to 8 random labels to visualize
sample = random.sample(label_files, min(8, len(label_files)))
print("Verifying samples:", sample)

for lf in sample:
    basename = os.path.splitext(lf)[0]
    img_path = find_image_for_label(basename)
    if img_path is None:
        print("Image for", basename, "not found in val folder. Skipping.")
        continue

    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    with open(os.path.join(LABELS_VAL, lf), "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, ww, hh = map(float, parts[1:])
        xmin = int((xc - ww/2) * w)
        ymin = int((yc - hh/2) * h)
        xmax = int((xc + ww/2) * w)
        ymax = int((yc + hh/2) * h)

        color = tuple(int(x) for x in ( (cls_id*37)%256, (cls_id*89)%256, (cls_id*151)%256 ))
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
        label = CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id)
        cv2.putText(img, label, (xmin, max(12, ymin-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    out_path = os.path.join(OUT_DIR, basename + "_vis.jpg")
    cv2.imwrite(out_path, img)
    print("Saved:", out_path)

print("Verification images saved to:", OUT_DIR)
