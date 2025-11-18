# scripts/convert_xml_to_yolo.py
"""
Convert Pascal VOC .xml annotations (possibly inside class subfolders)
to YOLO .txt files. Place resulting .txt into data/labels/train or data/labels/val
depending on whether the corresponding image is in data/images/train or data/images/val.
"""

import os
import xml.etree.ElementTree as ET

# CONFIG - update only if your folders are different
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)))  # scripts/ -> project root
ANNOTATIONS_DIR = os.path.join(PROJECT_ROOT, "data", "annotations")
IMAGES_TRAIN = os.path.join(PROJECT_ROOT, "data", "images", "train")
IMAGES_VAL = os.path.join(PROJECT_ROOT, "data", "images", "val")
LABELS_DIR = os.path.join(PROJECT_ROOT, "data", "labels")  # will contain train/ and val/

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

os.makedirs(os.path.join(LABELS_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(LABELS_DIR, "val"), exist_ok=True)

def find_image_in_splits(base_name):
    """
    Return 'train' or 'val' if the image with base_name exists in the images folders.
    Accepts common image extensions (.jpg, .jpeg, .png).
    """
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        train_path = os.path.join(IMAGES_TRAIN, base_name + ext)
        val_path = os.path.join(IMAGES_VAL, base_name + ext)
        if os.path.isfile(train_path):
            return "train"
        if os.path.isfile(val_path):
            return "val"
    return None

def convert_one_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.find('filename').text
    base_name = os.path.splitext(filename)[0]

    split = find_image_in_splits(base_name)
    if split is None:
        # If image not found in train/val, skip and warn
        print(f"[WARN] Image for '{base_name}' not found in train/val images. Skipping: {xml_path}")
        return False

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    out_txt_path = os.path.join(LABELS_DIR, split, base_name + ".txt")

    lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in CLASSES:
            print(f"[WARN] Unknown class '{cls_name}' in {xml_path} — skipping that object.")
            continue
        cls_id = CLASSES.index(cls_name)

        b = obj.find('bndbox')
        xmin = float(b.find('xmin').text)
        ymin = float(b.find('ymin').text)
        xmax = float(b.find('xmax').text)
        ymax = float(b.find('ymax').text)

        # normalize
        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height

        # clamp to [0,1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

    # write lines (if no objects, write empty file)
    with open(out_txt_path, "w") as f:
        f.write("\n".join(lines))

    return True

def main():
    xml_files = []
    for root_dir, _, files in os.walk(ANNOTATIONS_DIR):
        for fn in files:
            if fn.lower().endswith(".xml"):
                xml_files.append(os.path.join(root_dir, fn))

    print(f"Found {len(xml_files)} XML files under: {ANNOTATIONS_DIR}")
    converted = 0
    skipped = 0
    for xml in xml_files:
        ok = convert_one_xml(xml)
        if ok:
            converted += 1
        else:
            skipped += 1
    print(f"Done. Converted: {converted}, Skipped (image missing or errors): {skipped}")
    print("Label folders written to:", LABELS_DIR)

if __name__ == "__main__":
    main()
