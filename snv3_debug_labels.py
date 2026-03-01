
import json
from pathlib import Path

SOCCERNET_ROOT = Path("data/SoccerNet")
IMAGE_KEYS = ["image","img","file_name","filename","path","frame","frame_path","img_path"]

def find_bbox_nodes(obj):
    nodes=[]
    stack=[obj]
    while stack:
        cur=stack.pop()
        if isinstance(cur, dict):
            if "bboxes" in cur and isinstance(cur["bboxes"], list) and len(cur["bboxes"])>0:
                nodes.append(cur)
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return nodes

def pick_image_name(node):
    for k in IMAGE_KEYS:
        if k in node and isinstance(node[k], str):
            return node[k]
    if "image" in node and isinstance(node["image"], dict):
        for k in IMAGE_KEYS:
            if k in node["image"] and isinstance(node["image"][k], str):
                return node["image"][k]
    return None

def main():
    print("SOCCERNET_ROOT:", SOCCERNET_ROOT.resolve())
    print("Exists?:", SOCCERNET_ROOT.exists())
    label_files = list(SOCCERNET_ROOT.rglob("Labels-v3.json"))
    print("Found Labels-v3.json:", len(label_files))
    if not label_files:
        print("No Labels-v3.json found yet.")
        return

    lf = label_files[0]
    print("\nFirst label file:", lf)
    data = json.loads(lf.read_text())
    print("Top-level keys:", list(data.keys())[:50])

    nodes = find_bbox_nodes(data)
    print("Bbox-nodes found:", len(nodes))
    if nodes:
        n0 = nodes[0]
        print("Sample node keys:", list(n0.keys())[:40])
        print("Resolved image name:", pick_image_name(n0))
        print("First bbox sample:", n0["bboxes"][0])

if __name__ == "__main__":
    main()
