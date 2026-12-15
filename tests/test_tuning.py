"""Tuning identity (tuning.py): settings that don't change any number don't make a new tuning."""
from spiometrologyviewer import io, tuning


def test_min_images_not_part_of_tuning(tmp_path):
    cfg = {"analysis": "lens3d", "input": {"image_glob": "*_P4_*.lext", "min_images": 10}, "x": 1.0}
    io.save_config(tmp_path / "old.yaml", cfg, template=tmp_path / "missing.yaml")
    assert tuning.find({**cfg, "input": {"image_glob": "*_P4_*.lext", "min_images": 1}}, tmp_path) == "old"
    assert tuning.find({**cfg, "input": {"image_glob": "*.lext", "min_images": 10}}, tmp_path) is None
    assert tuning.find({**cfg, "x": 2.0}, tmp_path) is None
