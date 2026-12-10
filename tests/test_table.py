"""Homography, table plane and the success criterion."""

import mujoco
import numpy as np

from navbe import motion, table

H = np.array([[1e-3, 2e-5, 0.05], [-1e-5, -1e-3, 0.24], [1e-5, 2e-5, 1.0]])


def test_homography_round_trip() -> None:
    pixels = np.array([[0.0, 0.0], [320.0, 240.0], [640.0, 480.0]])
    xy = table.pixel_to_xy(H, pixels)
    np.testing.assert_allclose(xy[0], [0.05, 0.24])
    np.testing.assert_allclose(table.xy_to_pixel(H, xy), pixels, atol=1e-6)


def test_table_plane() -> None:
    tips = np.array([[x, y, 0.1 * x - 0.05 * y + 0.01] for x in (0.2, 0.35) for y in (-0.1, 0.1)])
    np.testing.assert_allclose(table.fit_table_plane(tips), [0.1, -0.05, 0.01], atol=1e-9)
    assert table.table_z_at(tips, 10.0, 0.0) == np.mean(tips[:, 2]) + 0.02  # clamped


def _covered_at(x: float, y: float, z: float) -> bool:
    model, data = motion.load()
    adr = model.joint("marker_free").qposadr.item()
    data.qpos[adr : adr + 7] = [x, y, z, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    return table.covered(model, data)


def test_covered() -> None:
    assert _covered_at(0.28, 0.0, 0.01)
    assert not _covered_at(0.28, 0.10, 0.01)  # beside the sheet
    assert not _covered_at(0.38, 0.0, 0.01)  # partly over the edge
    assert not _covered_at(0.28, 0.0, 0.08)  # held in the air
