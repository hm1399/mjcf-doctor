"""R1_CONVEX_DECOMP: Non-convex collision mesh convex decomposition via trimesh + CoACD."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from mjcf_doctor.loader import safe_compile
from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Finding, FixAction, Severity, TargetEngine

_NON_WATERTIGHT_DIST_RATIO = 0.005


def _load_trimesh(mesh_path: Path) -> trimesh.Trimesh:
    """Load mesh geometry strictly PIL-free (skipping textures/materials)."""
    loaded = trimesh.load(str(mesh_path), skip_materials=True)
    if isinstance(loaded, trimesh.Scene):
        # Extract pure (vertices, faces) manually so trimesh never invokes PIL material copies
        vert_parts: list[np.ndarray] = []
        face_parts: list[np.ndarray] = []
        vert_offset = 0
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            verts = np.asarray(geom.vertices, dtype=np.float64)
            if transform is not None and not np.allclose(transform, np.eye(4)):
                verts = trimesh.transformations.transform_points(verts, transform)
            faces = np.asarray(geom.faces, dtype=np.int64) + vert_offset
            vert_parts.append(verts)
            face_parts.append(faces)
            vert_offset += len(verts)
        if not face_parts:
            # Fallback for scenes without graph nodes
            for geom in loaded.geometry.values():
                if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                    continue
                verts = np.asarray(geom.vertices, dtype=np.float64)
                faces = np.asarray(geom.faces, dtype=np.int64) + vert_offset
                vert_parts.append(verts)
                face_parts.append(faces)
                vert_offset += len(verts)
        if not face_parts:
            raise ValueError(f"Empty mesh scene in {mesh_path}")
        return trimesh.Trimesh(
            vertices=np.vstack(vert_parts),
            faces=np.vstack(face_parts),
            process=False,
        )

    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"No triangle faces found in {mesh_path}")
    return trimesh.Trimesh(
        vertices=np.asarray(loaded.vertices, dtype=np.float64),
        faces=np.asarray(loaded.faces, dtype=np.int64),
        process=False,
    )


def assess_concavity(mesh: trimesh.Trimesh, threshold: float) -> tuple[bool, float]:
    """Return (is_non_convex, concavity_metric) per docs/ARCHITECTURE.md."""
    hull = mesh.convex_hull
    if mesh.is_watertight:
        hull_vol = abs(float(hull.volume))
        if hull_vol <= 1e-12:
            return False, 0.0
        mesh_vol = abs(float(mesh.volume))
        concavity = max(0.0, 1.0 - (mesh_vol / hull_vol))
        return concavity > threshold, concavity

    if mesh.is_convex:
        return False, 0.0

    extents = np.asarray(mesh.bounding_box.extents, dtype=np.float64)
    bbox_diag = float(np.linalg.norm(extents))
    if bbox_diag <= 1e-12:
        return False, 0.0

    # Pure-numpy exact distance from vertices to enclosing convex hull faces (no rtree dependency).
    # Every vertex of mesh lies inside or on its convex hull, so signed inward depth to plane f is
    # (n_f . v_face - n_f . p) >= 0; exact distance to hull boundary is min_f(depth_f).
    normals = np.asarray(hull.face_normals, dtype=np.float64)
    face_origins = np.asarray(hull.triangles[:, 0, :], dtype=np.float64)
    offsets = np.einsum("ij,ij->i", normals, face_origins)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) == 0 or len(normals) == 0:
        return False, 0.0
    max_dist = 0.0
    chunk = 2048
    for start in range(0, len(verts), chunk):
        v_chunk = verts[start : start + chunk]
        signed_inward = offsets[None, :] - v_chunk @ normals.T
        min_inward = np.min(np.maximum(signed_inward, 0.0), axis=1)
        cand = float(np.max(min_inward))
        if cand > max_dist:
            max_dist = cand
    ratio = max_dist / bbox_diag
    return ratio > _NON_WATERTIGHT_DIST_RATIO, ratio


def _resolve_mesh_file(ctx: RuleContext, mesh_name: str) -> Path | None:
    """Resolve an MjSpec mesh asset name to an on-disk file path."""
    if mesh_name in ctx.loaded.resolved_mesh_paths:
        p = ctx.loaded.resolved_mesh_paths[mesh_name]
        if p.is_file():
            return p

    mesh_asset = ctx.spec.mesh(mesh_name)
    if mesh_asset is None or not mesh_asset.file:
        return None

    if mesh_asset.file in ctx.loaded.resolved_mesh_paths:
        p = ctx.loaded.resolved_mesh_paths[mesh_asset.file]
        if p.is_file():
            return p

    raw = Path(mesh_asset.file)
    if raw.is_absolute() and raw.is_file():
        return raw

    base_candidates = [ctx.loaded.source_dir]
    if ctx.spec.modelfiledir:
        base_candidates.insert(0, Path(ctx.spec.modelfiledir))
    for base in base_candidates:
        if ctx.spec.meshdir:
            cand = (base / ctx.spec.meshdir / raw).resolve()
            if cand.is_file():
                return cand
        cand = (base / raw).resolve()
        if cand.is_file():
            return cand
    return None


def _copy_optional_attr(src: object, dst: object, name: str, *, as_list: bool = False) -> None:
    """Copy an attribute between MjSpec elements only when present in the active MuJoCo version."""
    if hasattr(src, name) and hasattr(dst, name):
        val = getattr(src, name)
        setattr(dst, name, list(val) if as_list else val)


def _copy_geom_collision_props(src: mujoco.MjsGeom, dst: mujoco.MjsGeom) -> None:
    """Copy collision/material/pose properties from original geom onto decomposed hull geom."""
    dst.type = mujoco.mjtGeom.mjGEOM_MESH
    for vec_attr in ("pos", "quat", "friction", "solref", "solimp", "rgba"):
        _copy_optional_attr(src, dst, vec_attr, as_list=True)
    # Note: `solmix` existed on MjsGeom in MuJoCo 3.x and moved to MjsOption in MuJoCo 4.x.
    for scalar_attr in (
        "contype",
        "conaffinity",
        "condim",
        "margin",
        "gap",
        "group",
        "priority",
        "solmix",
    ):
        _copy_optional_attr(src, dst, scalar_attr, as_list=False)
    if getattr(src, "material", None) and hasattr(dst, "material"):
        dst.material = src.material


def _walk_bodies(root: mujoco.MjsBody) -> list[mujoco.MjsBody]:
    bodies: list[mujoco.MjsBody] = []

    def _rec(b: mujoco.MjsBody) -> None:
        bodies.append(b)
        for child in b.bodies:
            _rec(child)

    _rec(root)
    return bodies


class R1ConvexDecompRule:
    """Detect non-convex collision meshes and decompose them deterministically using CoACD."""

    rule_id: str = "R1_CONVEX_DECOMP"
    name: str = "Non-Convex Collision Mesh Decomposition"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MUJOCO, TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec
        cfg = ctx.config

        decomposed_cache: dict[tuple[str, tuple[float, float, float]], list[str]] = {}
        existing_mesh_names = {m.name for m in spec.meshes}

        analyses: dict[Path, tuple[trimesh.Trimesh, bool, float]] = {}
        before = None
        if ctx.apply_fixes and cfg.convex_decomp:
            try:
                before = safe_compile(spec)
            except Exception:
                # Never estimate new inertials from replacement hulls.
                before = None
        protected = {name for pair in spec.pairs for name in (pair.geomname1, pair.geomname2)}
        for sensor in spec.sensors:
            if sensor.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                protected.add(sensor.objname)
            if sensor.reftype == mujoco.mjtObj.mjOBJ_GEOM:
                protected.add(sensor.refname)
        targets: list[tuple[mujoco.MjsBody, mujoco.MjsGeom]] = []
        for body in _walk_bodies(spec.worldbody):
            for geom in list(body.geoms):
                if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                if geom.contype == 0 and geom.conaffinity == 0:
                    continue
                if not geom.meshname:
                    continue
                targets.append((body, geom))

        for body, geom in targets:
            mesh_name = geom.meshname
            mesh_path = _resolve_mesh_file(ctx, mesh_name)
            glabel = geom.name or f"{body.name or 'world'}:{mesh_name}"

            if mesh_path is None:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R1.1",
                        severity=Severity.WARNING,
                        action=FixAction.WARN,
                        element=f"geom.{glabel}",
                        message=(
                            f"Collision mesh '{mesh_name}' could not be located on disk "
                            "for convexity check."
                        ),
                        before=mesh_name,
                        after=None,
                    )
                )
                continue

            try:
                if mesh_path not in analyses:
                    tri = _load_trimesh(mesh_path)
                    over_budget = cfg.coacd_max_faces > 0 and len(tri.faces) > cfg.coacd_max_faces
                    result = (
                        (False, 0.0) if over_budget else assess_concavity(tri, cfg.coacd_threshold)
                    )
                    analyses[mesh_path] = (tri, *result)
                tri, is_non_convex, metric = analyses[mesh_path]
            except Exception as exc:
                findings.append(
                    Finding(
                        self.rule_id,
                        "R1.1",
                        Severity.WARNING,
                        FixAction.WARN,
                        f"geom.{glabel}",
                        f"Cannot assess collision mesh {mesh_path.name}: {exc}",
                    )
                )
                continue
            face_count = len(tri.faces)
            if cfg.coacd_max_faces > 0 and face_count > cfg.coacd_max_faces:
                findings.append(
                    Finding(
                        self.rule_id,
                        "R1.2",
                        Severity.WARNING,
                        FixAction.SKIPPED,
                        f"geom.{glabel}",
                        f"Skipped convexity analysis and splitting above {cfg.coacd_max_faces} faces.",
                        {
                            "mesh": mesh_name,
                            "face_count": face_count,
                            "max_faces": cfg.coacd_max_faces,
                        },
                    )
                )
                continue
            if not is_non_convex:
                continue
            if not cfg.convex_decomp or not ctx.apply_fixes or ctx.out_dir is None:
                findings.append(
                    Finding(
                        self.rule_id,
                        "R1.1",
                        Severity.WARNING,
                        FixAction.WARN,
                        f"geom.{glabel}",
                        f"Non-convex collision mesh '{mesh_name}'. Check whether a convex hull is sufficient.",
                        {
                            "mesh": mesh_name,
                            "face_count": face_count,
                            "concavity": round(metric, 4),
                        },
                        opt_in="--convex-decomp",
                    )
                )
                continue
            is_world = body == spec.worldbody
            if (
                before is None
                or (geom.name and geom.name in protected)
                or (
                    not is_world
                    and (
                        not body.name
                        or spec.compiler.fusestatic
                        or int(spec.compiler.inertiafromgeom) == 1
                        or spec.compiler.settotalmass > 0
                    )
                )
            ):
                findings.append(
                    Finding(
                        self.rule_id,
                        "R1.3",
                        Severity.WARNING,
                        FixAction.SKIPPED,
                        f"geom.{glabel}",
                        "Cannot guarantee preservation of body inertia or explicit geometry references. Kept the mesh.",
                    )
                )
                continue

            orig_asset = spec.mesh(mesh_name)
            scale = (
                tuple(float(x) for x in orig_asset.scale)
                if orig_asset is not None
                else (1.0, 1.0, 1.0)
            )
            cache_key = (mesh_name, scale)

            if cache_key not in decomposed_cache:
                meshes_dir = ctx.out_dir / "meshes"
                meshes_dir.mkdir(parents=True, exist_ok=True)
                import coacd

                coacd.set_log_level("error")
                coacd_mesh = coacd.Mesh(
                    np.asarray(tri.vertices, dtype=np.float64),
                    np.asarray(tri.faces, dtype=np.int32),
                )
                parts = coacd.run_coacd(
                    coacd_mesh,
                    threshold=cfg.coacd_threshold,
                    max_convex_hull=cfg.coacd_max_convex_hull,
                    preprocess_mode="auto",
                    resolution=cfg.coacd_resolution,
                    mcts_nodes=cfg.coacd_mcts_nodes,
                    mcts_iterations=cfg.coacd_mcts_iterations,
                    max_ch_vertex=cfg.coacd_max_ch_vertex,
                    seed=cfg.coacd_seed,
                )

                if not parts:
                    findings.append(
                        Finding(
                            self.rule_id,
                            "R1.3",
                            Severity.WARNING,
                            FixAction.SKIPPED,
                            f"geom.{glabel}",
                            "No convex parts returned. Kept original geometry.",
                        )
                    )
                    continue
                # Never overwrite a previous candidate's hull with different bytes.
                hull_asset_names: list[str] = []
                for idx, (verts, faces) in enumerate(parts):
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    content = trimesh.exchange.obj.export_obj(mesh).encode()
                    identity = sha256(content + repr(cache_key).encode()).hexdigest()[:20]
                    part_filename = f"{identity}_vh_{idx:03d}.obj"
                    part_path = (meshes_dir / part_filename).resolve()
                    if not part_path.exists():
                        part_path.write_bytes(content)
                    elif part_path.read_bytes() != content:
                        raise ValueError(f"Conflicting generated mesh {part_filename}")
                    ctx.generated_meshes.append(part_path)

                    asset_name = f"{mesh_name}_vh_{idx:03d}"
                    while asset_name in existing_mesh_names:
                        asset_name = f"{asset_name}_d"
                    existing_mesh_names.add(asset_name)

                    new_mesh = spec.add_mesh(name=asset_name, file=str(part_path))
                    new_mesh.refpos = list(orig_asset.refpos)
                    new_mesh.refquat = list(orig_asset.refquat)
                    if scale != (1.0, 1.0, 1.0):
                        new_mesh.scale = list(scale)
                    ctx.loaded.resolved_mesh_paths[asset_name] = part_path
                    ctx.loaded.resolved_mesh_paths[str(part_path)] = part_path
                    hull_asset_names.append(asset_name)

                decomposed_cache[cache_key] = hull_asset_names

            hull_names = decomposed_cache[cache_key]
            # Snapshot the whole body's compiled inertial frame exactly once.
            # Each new part is a collision shape, not a new source of mass.
            if not is_world and not body.explicitinertial:
                bid = before.body(body.name).id
                body.mass = float(before.body_mass[bid])
                body.inertia = list(before.body_inertia[bid])
                body.ipos = list(before.body_ipos[bid])
                body.iquat = list(before.body_iquat[bid])
                body.explicitinertial = True
            for idx, hname in enumerate(hull_names):
                new_geom = body.add_geom()
                _copy_geom_collision_props(geom, new_geom)
                new_geom.meshname = hname
                new_geom.mass = 0.0
                if geom.frame is not None:
                    new_geom.set_frame(geom.frame)
                if geom.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT:
                    new_geom.quat = spec.resolve_orientation(
                        spec.compiler.degree, spec.compiler.eulerseq, geom.alt
                    )
                if geom.name:
                    new_geom.name = f"{geom.name}_vh_{idx:03d}"

            spec.delete(geom)

            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R1.1",
                    severity=Severity.WARNING,
                    action=FixAction.FIXED,
                    element=f"geom.{glabel}",
                    message=(
                        f"Decomposed non-convex collision mesh '{mesh_name}' "
                        f"(concavity={metric:.4f}, faces={face_count}) into {len(hull_names)} convex hulls."
                    ),
                    before={
                        "mesh": mesh_name,
                        "face_count": face_count,
                        "concavity": round(metric, 4),
                    },
                    after={"hulls": len(hull_names), "assets": hull_names},
                )
            )

        return findings
