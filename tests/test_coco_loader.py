# tests/test_coco_loader.py
import pytest
from src.data.coco_loader import COCOLoader

def test_loads_image_and_objects():
    loader = COCOLoader(
        images_dir="data/coco/val2014",
        annotations_path="data/coco/annotations/instances_val2014.json"
    )
    sample = loader[0]
    assert "image_id" in sample
    assert "image_path" in sample
    assert "gt_objects" in sample
    assert isinstance(sample["gt_objects"], list)
    assert len(sample["gt_objects"]) > 0

def test_length():
    loader = COCOLoader(
        images_dir="data/coco/val2014",
        annotations_path="data/coco/annotations/instances_val2014.json"
    )
    assert len(loader) == 40504  # COCO val2014 size
