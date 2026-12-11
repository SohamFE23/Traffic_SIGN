import json
from collections import defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "traffic_dataset"
SPLITS = ("train", "valid", "test")


def convert_split(split: str) -> int:
    image_dir = DATASET_DIR / split
    annotations_path = image_dir / "_annotations.coco.json"
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Missing COCO annotations: {annotations_path}")

    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    categories = {
        category["id"]: category["id"] - 1
        for category in data["categories"]
        if category["id"] != 0
    }
    annotations_by_image = defaultdict(list)
    for annotation in data["annotations"]:
        category_id = annotation["category_id"]
        if category_id not in categories:
            raise ValueError(f"Unknown category ID {category_id} in {annotations_path}")
        annotations_by_image[annotation["image_id"]].append(annotation)

    for image in data["images"]:
        image_path = image_dir / image["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        width, height = image["width"], image["height"]
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions in {annotations_path}: {image['file_name']}")

        lines = []
        for annotation in annotations_by_image[image["id"]]:
            x, y, box_width, box_height = annotation["bbox"]
            x_center = (x + box_width / 2) / width
            y_center = (y + box_height / 2) / height
            lines.append(
                f"{categories[annotation['category_id']]} "
                f"{x_center:.6f} {y_center:.6f} "
                f"{box_width / width:.6f} {box_height / height:.6f}"
            )

        image_path.with_suffix(".txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )

    return len(data["images"])


if __name__ == "__main__":
    for split_name in SPLITS:
        image_count = convert_split(split_name)
        print(f"{split_name}: converted labels for {image_count} images")
