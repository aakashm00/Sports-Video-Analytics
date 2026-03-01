import json, random, shutil, zipfile
from pathlib import Path
from tqdm import tqdm
import cv2

SOCCERNET_ROOT = Path("data/SoccerNet")
OUT_ROOT = Path("data/snv3_yolo_mvp")

MAX_GAMES = 40        # startup MVP; raise later
FRAME_STRIDE = 5      # sample every 5th frame inside Frames-v3.zip
TRAIN_RATIO = 0.9
SEED = 42

random.seed(SEED)

# SoccerNet class strings -> YOLO ids
PLAYER_CLASSES = {"Player team left", "Player team right"}
GK_CLASSES     = {"Goalkeeper team left", "Goalkeeper team right"}
REF_CLASSES    = {"Main referee", "Side referee"}
BALL_CLASSES   = {"Ball"}

CLASS_TO_ID = {}
for c in PLAYER_CLASSES: CLASS_TO_ID[c] = 0
for c in GK_CLASSES:     CLASS_TO_ID[c] = 1
for c in REF_CLASSES:    CLASS_TO_ID[c] = 2
for c in BALL_CLASSES:   CLASS_TO_ID[c] = 3

NAMES = {0:"player", 1:"goalkeeper", 2:"referee", 3:"ball"}

def ensure_dirs():
    for s in ["train", "val"]:
        (OUT_ROOT / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / s).mkdir(parents=True, exist_ok=True)

def yolo_line(cls_id, x1, y1, x2, y2, W, H):
    x1 = max(0.0, min(float(x1), W-1))
    x2 = max(0.0, min(float(x2), W-1))
    y1 = max(0.0, min(float(y1), H-1))
    y2 = max(0.0, min(float(y2), H-1))

    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw < 2 or bh < 2:
        return None

    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    nw = bw / W
    nh = bh / H

    return f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"

def iter_action_and_replay_items(labels):
    """
    actions/replays are dicts keyed by frame filename.
    Return tuples: (frame_key, node_dict)
    """
    for sec in ["actions", "replays"]:
        d = labels.get(sec, {})
        if isinstance(d, dict):
            for k, node in d.items():
                if isinstance(node, dict) and "bboxes" in node and "imageMetadata" in node:
                    yield k, node

def build_frame_to_boxes(labels):
    """
    Build mapping:
      localpath -> { frame_key -> [(cls_id,x1,y1,x2,y2), ...] }
    localpath tells which folder inside Frames-v3.zip the images belong to.
    """
    # Usually localpath is constant for a game; we just read it from first node.
    localpath = None
    mapping = {}

    for frame_key, node in iter_action_and_replay_items(labels):
        imd = node["imageMetadata"]
        if localpath is None:
            localpath = imd.get("localpath")

        boxes = []
        for bb in node.get("bboxes", []):
            if not isinstance(bb, dict):
                continue
            cls = bb.get("class")
            if cls not in CLASS_TO_ID:
                continue
            pts = bb.get("points", {})
            if not isinstance(pts, dict):
                continue
            x1, x2, y1, y2 = pts.get("x1"), pts.get("x2"), pts.get("y1"), pts.get("y2")
            if None in (x1, x2, y1, y2):
                continue
            boxes.append((CLASS_TO_ID[cls], x1, y1, x2, y2))

        if boxes:
            mapping[frame_key] = boxes

    return localpath, mapping

def main():
    ensure_dirs()

    zips = sorted(SOCCERNET_ROOT.rglob("Frames-v3.zip"))
    if not zips:
        raise RuntimeError("No Frames-v3.zip found. Let the download finish.")

    zips = zips[:MAX_GAMES]
    samples = []

    for zpath in tqdm(zips, desc="Indexing games"):
        game_dir = zpath.parent
        labels_path = game_dir / "Labels-v3.json"
        if not labels_path.exists():
            continue

        labels = json.loads(labels_path.read_text())
        localpath, frame_to_boxes = build_frame_to_boxes(labels)

        if not frame_to_boxes:
            continue

        # Extract needed frames from zip efficiently (stride)
        tmp = game_dir / "_tmp_frames"
        tmp.mkdir(exist_ok=True)

        with zipfile.ZipFile(zpath, "r") as z:
            names = [n for n in z.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
            names.sort()

            # Only consider files that end with our frame_key (0.png etc.)
            # Because zips may contain nested directories.
            # We'll sample with stride after filtering.
            frame_keys = set(frame_to_boxes.keys())
            filtered = [n for n in names if Path(n).name in frame_keys]

            # stride sampling
            filtered = filtered[::FRAME_STRIDE]

            for n in filtered:
                base = Path(n).name
                out_img = tmp / base
                if not out_img.exists():
                    z.extract(n, tmp)
                    # zipfile extracts nested paths under tmp; handle that:
                    extracted = tmp / n
                    if extracted.exists():
                        extracted.rename(out_img)
                    else:
                        # sometimes zip stores without folders
                        pass

                samples.append((out_img, frame_to_boxes[base]))

    if not samples:
        raise RuntimeError("No samples created. Check that Frames-v3.zip contains the same frame keys as Labels-v3.json.")

    random.shuffle(samples)
    n_train = int(len(samples) * TRAIN_RATIO)
    train, val = samples[:n_train], samples[n_train:]

    def write_split(split, split_name):
        for img_path, boxes in tqdm(split, desc=f"Writing {split_name}"):
            dst_img = OUT_ROOT / "images" / split_name / img_path.name
            shutil.copy2(img_path, dst_img)

            img = cv2.imread(str(dst_img))
            if img is None:
                continue
            H, W = img.shape[:2]

            lines = []
            for cls_id, x1, y1, x2, y2 in boxes:
                line = yolo_line(cls_id, x1, y1, x2, y2, W, H)
                if line:
                    lines.append(line)

            (OUT_ROOT / "labels" / split_name / (dst_img.stem + ".txt")).write_text("\n".join(lines))

    write_split(train, "train")
    write_split(val, "val")

    # data.yaml for Ultralytics
    (OUT_ROOT / "data.yaml").write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n" +
        "".join([f"  {i}: {NAMES[i]}\n" for i in sorted(NAMES.keys())])
    )

    print(f"\n✅ Done. YOLO dataset ready at: {OUT_ROOT}")
    print(f"Samples: {len(samples)} (train {len(train)} / val {len(val)})")
    print("Classes:", NAMES)

if __name__ == "__main__":
    main()
