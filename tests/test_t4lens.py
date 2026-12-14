"""T4 lens (templates). A synthetic 1 um/px lens: dark rim with a thin bright ring inside it, a bright
vignetted centre, a stitching seam step, a grainy outer zone, two dark dots, an outlined defect and a
scratch."""
import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from spiometrologyviewer import analyses, pipeline, t4lens

CONFIG = Path(__file__).resolve().parents[1] / "project_template" / "configs" / "T4_lens.yaml"
N, C = 1000, 500                    # image size, centre
RIM, RING = 480, 450                # outer edge of the dark lens, bright ring (px = um)
DOTS = [(380, 420), (640, 560)]     # (x, y), radius 5
OUTLINE = (420, 600)                # a defect showing only its dark outline, radius 8
LINE = ((560, 330), (650, 400))     # a scratch, 2 px wide


@pytest.fixture(scope="module")
def cfg():
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    c["lens"]["search_um"] = [RING + 15, RIM + 60]
    return c


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:N, :N].astype(np.float32)
    r = np.hypot(xx - C, yy - C)
    img = np.where(r < RIM, 40 + 140 * np.exp(-(r / 300) ** 2), 170).astype(np.float32)
    img[np.abs(r - RING) < 1.5] = 200                                  # thin bright ring
    img[(xx >= C) & (r < RIM)] *= 1.06                                 # stitching seam step
    grain = np.clip((r - 250) / 60, 0, 1) * (r < RING - 2)            # grainy outer zone
    img += rng.normal(0, 1, img.shape) * (0.6 + 4 * grain)
    for x, y in DOTS:
        cv2.circle(img, (x, y), 5, float(img[y, x] * 0.4), -1)
    cv2.circle(img, OUTLINE, 8, float(img[OUTLINE[1], OUTLINE[0]] * 0.5), 2)
    p0, p1 = LINE
    line = np.zeros_like(img, np.uint8)
    cv2.line(line, p0, p1, 1, 2)
    img[line > 0] *= 0.6
    g = np.clip(img, 0, 255).astype(np.uint8)
    return np.dstack([g] * 3)


@pytest.fixture(scope="module")
def state(cfg):
    s = {"name": "17013_2_T4_001_G001_I", "path": Path("x.tif"), "raw": synthetic()}
    return pipeline.run_steps(s, cfg, t4lens.STEPS)


def test_registered(cfg):
    assert analyses.name_of(cfg) == "t4_lens"
    assert analyses.steps(cfg) is t4lens.STEPS
    assert [m.column for m in analyses.default_metrics("t4_lens")] == [m.column for m in t4lens.METRICS]


def test_finds_ring(state):
    assert state["lens"].found
    assert abs(state["lens"].ring_radius - RING) < 3
    assert not state["valid"][C, C]                                    # apex left out


def test_objects(state):
    objs = state["analysis"].objects
    particles = [o for o in objs if o["class"] == "particle"]
    fibres = [o for o in objs if o["class"] == "fibre"]
    assert len(objs) == 4, [(o["class"], round(o["cx"]), round(o["cy"])) for o in objs]
    for x, y in [*DOTS, OUTLINE]:
        assert any(abs(o["cx"] - x) < 3 and abs(o["cy"] - y) < 3 for o in particles)
    assert len(fibres) == 1 and fibres[0]["length_um"] > 90


def test_metrics(state):
    m = state["metrics"]
    assert m["particle_count"] == 3 and m["fibre_count"] == 1 and m["large_defect_count"] == 0
    assert 16 < m["particle_max_diam_um"] < 22      # the outlined defect, filled in
    assert m["noise_edge"] > 2 * m["noise_inner"]
    assert "offset_um" not in m


def test_fixed_threshold_flags_grain(cfg, state):
    """Without the noise term the grainy zone gives false objects: the noise term is what keeps it clean."""
    c = copy.deepcopy(cfg)
    c["dark"].update(t_ratio=0.93, k_noise=0, k_noise_low=0)
    dark = t4lens.detect_dark(state["ratio"], state["valid"], state["noise"], c)
    assert (dark & state["edge_band"]).any()


def test_gui_views(cfg, state):
    for ui in t4lens.step_ui():
        for view in ui.views.values():
            assert view(state, cfg).shape == (N, N, 3)
        if ui.info:
            assert ui.info(state, cfg)
