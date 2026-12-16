"""Synthetic 3D surface patches, in millimeters, and geometric measurements."""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "relief"
DEPTHS = (0.5, 1.0, 1.5, 2.0)
ANGLES = (0, 45, 90, 135)


def patch(wavy, depth, angle):
    # Sample a groove on a local flat patch, then rotate around the surface normal.
    u, v = np.meshgrid(np.linspace(-20, 20, 41), np.linspace(-10, 10, 41))
    line = 2 * np.sin(u * np.pi / 10) if wavy else 0
    z = -depth * np.exp(-0.5 * ((v - line) / 0.8) ** 2)
    a = np.deg2rad(angle)
    return np.column_stack(
        [
            (u * np.cos(a) - v * np.sin(a)).ravel(),
            (u * np.sin(a) + v * np.cos(a)).ravel(),
            z.ravel(),
        ]
    )


def measure(xyz):
    # PCA of the rectangular patch recovers its long axis up to a sign.
    xy = xyz[:, :2] - xyz[:, :2].mean(0)
    axis = np.linalg.eigh(xy.T @ xy)[1][:, -1]
    angle = int(round(np.rad2deg(np.arctan2(axis[1], axis[0])) / 45)) % 4 * 45
    along = np.rint(xy @ axis).astype(int)
    across = xy @ np.array([-axis[1], axis[0]])
    deepest = [
        across[np.argmin(np.where(along == u, xyz[:, 2], np.inf))]
        for u in np.unique(along)
    ]
    shape = "wavy" if np.std(deepest) > 0.5 else "straight"
    return shape, round(float(-xyz[:, 2].min()), 1), angle


def export():
    for wavy in [False, True]:
        xyz = patch(wavy, 1.0, 45)
        name = measure(xyz)[0]
        header = f"ply\nformat ascii 1.0\ncomment synthetic millimeters\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header"
        np.savetxt(ROOT / (name + ".ply"), xyz, fmt="%.5f", header=header, comments="")


if __name__ == "__main__":
    export()
