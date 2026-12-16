"""Shared pytest fixtures for mjcf-doctor unit and smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_watertight_l_prism() -> trimesh.Trimesh:
    """Build an exact watertight non-convex L-shaped prism (12 vertices, 20 triangles)."""
    # 2D L-polygon CCW in XY:
    # 0:(0,0), 1:(0.2,0), 2:(0.2,0.05), 3:(0.05,0.05), 4:(0.05,0.2), 5:(0,0.2)
    xy = [
        (0.0, 0.0),
        (0.2, 0.0),
        (0.2, 0.05),
        (0.05, 0.05),
        (0.05, 0.2),
        (0.0, 0.2),
    ]
    z0, z1 = 0.0, 0.05
    verts = np.array(
        [(x, y, z0) for x, y in xy] + [(x, y, z1) for x, y in xy],
        dtype=np.float64,
    )
    # Bottom cap (z0, normal -Z -> CW from top)
    bottom = [
        (0, 2, 1),
        (0, 3, 2),
        (0, 4, 3),
        (0, 5, 4),
    ]
    # Top cap (z1, normal +Z -> CCW from top)
    top = [
        (6, 7, 8),
        (6, 8, 9),
        (6, 9, 10),
        (6, 10, 11),
    ]
    # Side quads (outward normals)
    sides: list[tuple[int, int, int]] = []
    n = 6
    for i in range(n):
        j = (i + 1) % n
        sides.append((i, j, n + j))
        sides.append((i, n + j, n + i))

    faces = np.array(bottom + top + sides, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight
    assert not mesh.is_convex
    return mesh


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def l_shaped_stl(tmp_path: Path) -> Path:
    """Create a watertight non-convex L-shaped STL mesh in tmp_path."""
    mesh = _make_watertight_l_prism()
    out = tmp_path / "l_bracket.stl"
    mesh.export(str(out))
    return out


@pytest.fixture
def convex_box_stl(tmp_path: Path) -> Path:
    """Create a watertight convex box STL mesh in tmp_path."""
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    out = tmp_path / "convex_box.stl"
    mesh.export(str(out))
    return out
