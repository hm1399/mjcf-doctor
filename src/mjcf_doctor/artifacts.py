"""Package file-backed assets and verify saved MJCF against the compiled candidate."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from mjcf_doctor.loader import LoadedModel, canonical_xml, compute_sha256, load_model, safe_compile


def inertia_tensor(m: mujoco.MjModel, i: int) -> np.ndarray:
    """Return the inertia about the center of mass in body coordinates."""
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, m.body_iquat[i])
    rot = mat.reshape(3, 3)
    return (rot * m.body_inertia[i]) @ rot.T


def _check_round_trip(expected: mujoco.MjModel, actual: mujoco.MjModel) -> None:
    # The XML writer rounds values. Fail on meaningful dynamics or limit changes.
    for name in ("nbody", "njnt", "ngeom", "nq", "nv", "nu", "nexclude", "npair", "nsensor"):
        if getattr(expected, name) != getattr(actual, name):
            raise ValueError(f"{name} changed after XML reload")
    for name in (
        "body_parentid",
        "jnt_type",
        "jnt_limited",
        "geom_contype",
        "geom_conaffinity",
        "exclude_signature",
    ):
        if not np.array_equal(getattr(expected, name), getattr(actual, name)):
            raise ValueError(f"{name} changed after XML reload")
    for name in ("body_mass", "body_ipos", "jnt_range", "dof_damping", "dof_armature", "jnt_axis"):
        if not np.allclose(getattr(expected, name), getattr(actual, name), rtol=2e-5, atol=1e-9):
            raise ValueError(f"{name} changed after XML reload")
    for bid in range(1, expected.nbody):
        a, b = inertia_tensor(expected, bid), inertia_tensor(actual, bid)
        if np.linalg.norm(a - b) > max(1e-12, 5e-5 * np.linalg.norm(a)):
            raise ValueError(
                f"Inertia changed after reload for body {expected.body(bid).name or bid}"
            )


def _bundle(loaded: LoadedModel, out: Path) -> list[str]:
    spec = loaded.spec
    directory = Path(spec.modelfiledir or loaded.source_dir)
    files = set()

    def copy_asset(filename: str, subdir: str) -> str:
        p = Path(filename)
        if spec.strippath and not p.is_absolute():
            p = Path(p.name)
        source = (directory / subdir / p).resolve()
        if not source.is_file():
            raise ValueError(f"Missing asset during export: {source}")
        digest = compute_sha256(source)
        # Content-addressed names keep the same references across output directories.
        name = digest[:24] + source.suffix.lower()
        if "_vh_" in source.stem and source.parent.name == "meshes":
            name = source.name
        target = out / "meshes" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source != target.resolve():
            if target.exists() and compute_sha256(target) != digest:
                raise ValueError(f"Conflicting asset {target.name}")
            if not target.exists():
                shutil.copyfile(source, target)
        relative = target.relative_to(out).as_posix()
        files.add(relative)
        return relative

    for assets, base in (
        (spec.meshes, spec.meshdir),
        (spec.textures, spec.texturedir),
        (spec.hfields, spec.meshdir),
        (spec.skins, spec.meshdir),
    ):
        for asset in assets:
            if getattr(asset, "file", ""):
                if not asset.name:
                    asset.name = Path(asset.file).stem
                asset.file = copy_asset(asset.file, base or "")
            cube = getattr(asset, "cubefiles", None)
            if cube is not None and any(cube):
                asset.cubefiles = [copy_asset(f, base or "") if f else "" for f in cube]
    spec.meshdir = ""
    spec.texturedir = ""
    spec.compiler.meshdir = ""
    spec.compiler.texturedir = ""
    spec.strippath = False
    spec.modelfiledir = str(out) + os.sep
    return sorted(files)


def export_verified(loaded: LoadedModel, destination: Path) -> tuple[LoadedModel, str, list[str]]:
    """Do not promote a candidate that fails to reopen at its destination."""
    expected = safe_compile(loaded.spec)
    files = _bundle(loaded, destination.parent)
    text = canonical_xml(loaded.spec)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".xml", mode="w", encoding="utf-8", delete=False
    ) as stream:
        candidate = Path(stream.name)
        stream.write(text)
    try:
        reloaded = load_model(candidate)
        _check_round_trip(expected, safe_compile(reloaded.spec))
        candidate.replace(destination)
        reloaded.input_path = destination
        return reloaded, text, files
    finally:
        candidate.unlink(missing_ok=True)
