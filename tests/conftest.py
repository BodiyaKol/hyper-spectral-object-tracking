import csv

import pytest

SEQUENCE_COLUMNS = [
    "split",
    "sensor",
    "sequence",
    "version",
    "effective_version",
    "is_effective",
    "origin",
    "gt_source",
    "has_groundtruth",
    "has_init_rect",
    "n_gt",
    "n_frames_hsi",
    "n_frames_false_color",
]
INVENTORY_COLUMNS = [
    "kind",
    "split",
    "sensor_folder",
    "sensor",
    "is_false_color",
    "sequence",
    "remote_path",
    "frame_width",
    "frame_height",
    "cube_width",
    "cube_height",
    "frame_bit_depth",
    "value_max",
    "value_p99",
    "effective_bits",
]


def moving_boxes(n, step=1.0, size=10.0, start=(10.0, 10.0)):
    """Boxes of a fixed size moving ``step`` px per frame along x."""
    return [(start[0] + index * step, start[1], size, size) for index in range(n)]


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


@pytest.fixture
def make_inventory(tmp_path):
    """Build a synthetic results/inventory folder; returns its path.

    Each video dict needs ``sensor``, ``sequence`` and ``boxes``; optional:
    ``split`` (training), ``origin`` (hot2026), ``gt_source`` (false_color),
    ``frame`` ((512, 256)), ``is_effective`` (True), ``has_groundtruth`` (True),
    ``write_gt`` (True), ``value_max``/``value_p99``/``effective_bits`` (HSI row),
    ``n_frames`` (archive frames, default ``len(boxes)``).
    """

    def build(videos, name="inventory"):
        root = tmp_path / name
        sequences, inventory = [], []
        for video in videos:
            split = video.get("split", "training")
            sensor, sequence = video["sensor"], video["sequence"]
            side = video.get("gt_source", "false_color")
            width, height = video.get("frame", (512, 256))
            prefix = "training/update" if split == "update" else split
            boxes = video["boxes"]
            for false_color in (False, True):
                folder = f"HSI-{sensor}" + ("-FalseColor" if false_color else "")
                inventory.append(
                    {
                        "kind": "zip",
                        "split": split,
                        "sensor_folder": folder,
                        "sensor": sensor,
                        "is_false_color": false_color,
                        "sequence": sequence,
                        "remote_path": f"{prefix}/{folder}/{sequence}.zip",
                        "frame_width": width if false_color else width * 4,
                        "frame_height": height if false_color else height * 4,
                        "cube_width": width,
                        "cube_height": height,
                        "frame_bit_depth": 8 if false_color else 16,
                        "value_max": "" if false_color else video.get("value_max", ""),
                        "value_p99": "" if false_color else video.get("value_p99", ""),
                        "effective_bits": "" if false_color else video.get("effective_bits", ""),
                    }
                )
                is_source = (side == "false_color") == false_color
                if is_source and video.get("write_gt", True):
                    gt_file = root / "gt" / split / folder / f"{sequence}.txt"
                    gt_file.parent.mkdir(parents=True, exist_ok=True)
                    gt_file.write_text(
                        "\n".join("\t".join(str(value) for value in box) for box in boxes) + "\n",
                        encoding="utf-8",
                    )
            sequences.append(
                {
                    "split": split,
                    "sensor": sensor,
                    "sequence": sequence,
                    "version": split,
                    "effective_version": video.get("effective_version", split),
                    "is_effective": video.get("is_effective", True),
                    "origin": video.get("origin", "hot2026"),
                    "gt_source": side,
                    "has_groundtruth": video.get("has_groundtruth", True),
                    "has_init_rect": not video.get("has_groundtruth", True),
                    "n_gt": len(boxes),
                    "n_frames_hsi": video.get("n_frames", len(boxes)),
                    "n_frames_false_color": video.get("n_frames", len(boxes)),
                }
            )
        root.mkdir(parents=True, exist_ok=True)
        _write_csv(root / "sequences.csv", SEQUENCE_COLUMNS, sequences)
        _write_csv(root / "inventory.csv", INVENTORY_COLUMNS, inventory)
        return root

    return build
