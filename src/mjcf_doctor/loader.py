"""Format detection, pre-load XML AST preprocessing, MjSpec loading, and safe compilation."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import mujoco

from mjcf_doctor.types import InputModelError, ModelFormat


@dataclass(slots=True)
class LoadedModel:
    """Bundle returned by load_model containing MjSpec and provenance metadata."""

    spec: mujoco.MjSpec
    input_path: Path
    source_dir: Path
    model_format: ModelFormat
    sha256: str
    baseline_xml: str
    urdf_continuous_joints: set[str] = field(default_factory=set)
    urdf_floating_joints: set[str] = field(default_factory=set)
    urdf_limits: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    resolved_mesh_paths: dict[str, Path] = field(default_factory=dict)
    dropped_unsupported_visual_meshes: list[str] = field(default_factory=list)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def detect_format(root: ET.Element) -> ModelFormat:
    """Detect whether parsed XML root represents a URDF or MJCF document."""
    tag = root.tag.split("}")[-1].lower()
    if tag == "robot":
        return ModelFormat.URDF
    if tag == "mujoco":
        return ModelFormat.MJCF
    raise InputModelError(
        f"Unsupported XML root tag <{root.tag}>; expected <robot> (URDF) or <mujoco> (MJCF)."
    )


def _find_package_root(pkg_name: str, start_dir: Path) -> Path | None:
    """Search ancestor directories for a ROS package matching pkg_name."""
    for candidate in (start_dir, *start_dir.parents):
        # Case 1: candidate itself is named pkg_name (or contains package.xml with <name>pkg_name</name>)
        pkg_xml = candidate / "package.xml"
        if pkg_xml.is_file():
            try:
                tree = ET.parse(pkg_xml)
                name_elem = tree.getroot().find("name")
                if name_elem is not None and (name_elem.text or "").strip() == pkg_name:
                    return candidate
            except ET.ParseError:
                pass
        if candidate.name == pkg_name:
            return candidate
        # Case 2: direct child directory named pkg_name
        child = candidate / pkg_name
        if child.is_dir():
            return child
    return None


def resolve_package_uri(
    uri: str,
    source_dir: Path,
    package_paths: dict[str, Path],
) -> Path:
    """Resolve a ROS package://<pkg>/<relpath> URI to an existing absolute path."""
    parsed = urlparse(uri)
    pkg_name = parsed.netloc
    rel_path = parsed.path.lstrip("/")
    if not pkg_name or not rel_path:
        raise InputModelError(f"Malformed package:// URI: {uri!r}")

    if pkg_name in package_paths:
        base_dir = package_paths[pkg_name].resolve()
    else:
        discovered = _find_package_root(pkg_name, source_dir)
        if discovered is None:
            raise InputModelError(
                f"Unresolved ROS package URI {uri!r}: package {pkg_name!r} not found. "
                f"Pass --package-path {pkg_name}=/path/to/{pkg_name}."
            )
        base_dir = discovered.resolve()

    resolved = (base_dir / rel_path).resolve()
    if not resolved.is_file():
        raise InputModelError(f"Mesh asset referenced by {uri!r} does not exist at {resolved}")
    return resolved


def _resolve_urdf_mesh_filename(
    filename: str,
    source_dir: Path,
    package_paths: dict[str, Path],
) -> Path:
    """Resolve a URDF <mesh filename='...'> attribute to an existing absolute path."""
    if filename.startswith("package://"):
        return resolve_package_uri(filename, source_dir, package_paths)
    if filename.startswith("file://"):
        parsed = urlparse(filename)
        candidate = Path(parsed.path).resolve()
    else:
        raw_path = Path(filename)
        candidate = (
            raw_path.resolve() if raw_path.is_absolute() else (source_dir / raw_path).resolve()
        )
    if not candidate.is_file():
        raise InputModelError(f"URDF mesh file not found: {filename!r} (resolved to {candidate})")
    return candidate


_MUJOCO_SUPPORTED_MESH_EXTS = frozenset({".stl", ".obj", ".msh"})


def _preprocess_urdf_ast(
    root: ET.Element,
    source_dir: Path,
    package_paths: dict[str, Path],
) -> tuple[set[str], set[str], dict[str, Path], list[str]]:
    """Preprocess URDF XML AST in-place before loading into MjSpec.

    1. Resolve package:// and relative mesh filenames to absolute paths.
    2. Drop <visual> elements referencing MuJoCo-unsupported mesh formats (e.g. .dae) with warning.
    3. Record URDF continuous & floating joints for downstream R5 validation.
    4. Inject/update <mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>.
    """
    continuous_joints: set[str] = set()
    floating_joints: set[str] = set()
    resolved_meshes: dict[str, Path] = {}
    dropped_visuals: list[str] = []

    for joint_elem in root.findall(".//joint"):
        jtype = (joint_elem.get("type") or "").strip().lower()
        jname = (joint_elem.get("name") or "").strip()
        if jname:
            if jtype == "continuous":
                continuous_joints.add(jname)
            elif jtype == "floating":
                floating_joints.add(jname)

    # First resolve all mesh filenames and detect unsupported visual-only mesh formats (e.g. .dae)
    for link_elem in root.findall(".//link"):
        for visual_elem in list(link_elem.findall("visual")):
            mesh_elem = visual_elem.find(".//mesh")
            if mesh_elem is None:
                continue
            filename = (mesh_elem.get("filename") or "").strip()
            if not filename:
                continue
            resolved = _resolve_urdf_mesh_filename(filename, source_dir, package_paths)
            if resolved.suffix.lower() not in _MUJOCO_SUPPORTED_MESH_EXTS:
                link_elem.remove(visual_elem)
                dropped_visuals.append(resolved.name)

    for mesh_elem in root.findall(".//mesh"):
        filename = (mesh_elem.get("filename") or "").strip()
        if not filename:
            continue
        resolved = _resolve_urdf_mesh_filename(filename, source_dir, package_paths)
        mesh_elem.set("filename", str(resolved))
        resolved_meshes[resolved.stem] = resolved
        resolved_meshes[resolved.name] = resolved
        resolved_meshes[str(resolved)] = resolved

    mujoco_elem = root.find("mujoco")
    if mujoco_elem is None:
        mujoco_elem = ET.SubElement(root, "mujoco")
    compiler_elem = mujoco_elem.find("compiler")
    if compiler_elem is None:
        compiler_elem = ET.SubElement(mujoco_elem, "compiler")

    # Guardrail #1: preserve visual meshes, keep static base_link distinct, keep resolved paths.
    compiler_elem.set("discardvisual", "false")
    compiler_elem.set("fusestatic", "false")
    compiler_elem.set("strippath", "false")

    return continuous_joints, floating_joints, resolved_meshes, dropped_visuals


def _collect_mjcf_mesh_paths(root: ET.Element, source_dir: Path) -> dict[str, Path]:
    """Collect and validate mesh paths referenced by an MJCF document."""
    compiler_elem = root.find("compiler")
    meshdir = ""
    if compiler_elem is not None:
        meshdir = (compiler_elem.get("meshdir") or compiler_elem.get("assetdir") or "").strip()
    mesh_base = (source_dir / meshdir).resolve() if meshdir else source_dir.resolve()

    resolved_meshes: dict[str, Path] = {}
    for mesh_elem in root.findall(".//asset/mesh"):
        file_attr = (mesh_elem.get("file") or "").strip()
        if not file_attr:
            continue
        raw_path = Path(file_attr)
        candidate = (
            raw_path.resolve() if raw_path.is_absolute() else (mesh_base / raw_path).resolve()
        )
        if not candidate.is_file():
            raise InputModelError(
                f"MJCF mesh asset not found: {file_attr!r} (resolved to {candidate})"
            )
        mname = (mesh_elem.get("name") or candidate.stem).strip()
        resolved_meshes[mname] = candidate
        resolved_meshes[file_attr] = candidate
        resolved_meshes[str(candidate)] = candidate
    return resolved_meshes


def safe_compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """Compile an MjSpec exclusively on spec.copy() to prevent in-place corruption on failure."""
    return spec.copy().compile()


def load_model(
    input_path: Path | str,
    package_paths: dict[str, Path] | None = None,
) -> LoadedModel:
    """Load a URDF or MJCF file into a fresh mujoco.MjSpec with pre-load guardrails applied."""
    path = Path(input_path).resolve()
    if not path.is_file():
        raise InputModelError(f"Input file not found: {input_path}")

    sha256 = compute_sha256(path)
    source_dir = path.parent
    pkg_map = {k: Path(v) for k, v in (package_paths or {}).items()}

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise InputModelError(f"Failed to read input file {path}: {exc}") from exc

    try:
        root = ET.fromstring(raw_text)
    except ET.ParseError as exc:
        raise InputModelError(f"Malformed XML in {path}: {exc}") from exc

    model_format = detect_format(root)
    continuous_joints: set[str] = set()
    floating_joints: set[str] = set()
    resolved_meshes: dict[str, Path] = {}

    dropped_visuals: list[str] = []
    urdf_limits: dict[str, tuple[float | None, float | None]] = {}
    fallback_source_xml = raw_text
    if model_format is ModelFormat.URDF:
        continuous_joints, floating_joints, resolved_meshes, dropped_visuals = _preprocess_urdf_ast(
            root, source_dir, pkg_map
        )
        # MuJoCo disables inverted and partial limits on import. Remember
        # the author's intent before that distinction disappears.
        for joint in root.findall("joint"):
            if joint.get("type") not in {"revolute", "prismatic"}:
                continue
            limit = joint.find("limit")
            name = joint.get("name", "")
            try:
                lower = (
                    float(limit.attrib["lower"])
                    if limit is not None and "lower" in limit.attrib
                    else None
                )
                upper = (
                    float(limit.attrib["upper"])
                    if limit is not None and "upper" in limit.attrib
                    else None
                )
            except ValueError as exc:
                raise InputModelError(f"Invalid URDF limits on {name}") from exc
            urdf_limits[name] = (lower, upper)
        preprocessed_xml = ET.tostring(root, encoding="unicode")
        fallback_source_xml = preprocessed_xml
        try:
            spec = mujoco.MjSpec.from_string(preprocessed_xml)
        except Exception as exc:
            raise InputModelError(f"MjSpec failed to parse URDF {path}: {exc}") from exc
        # Ensure MjSpec knows where to resolve any relative assets
        spec.modelfiledir = str(source_dir)
    else:
        resolved_meshes = _collect_mjcf_mesh_paths(root, source_dir)
        try:
            spec = mujoco.MjSpec.from_file(str(path))
        except Exception as exc:
            raise InputModelError(f"MjSpec failed to parse MJCF {path}: {exc}") from exc

    # Ensure every mesh asset has a clean path map for R1 convex decomposition
    mesh_base_dir = Path(spec.modelfiledir or str(source_dir))
    if spec.meshdir:
        mesh_base_dir = (mesh_base_dir / spec.meshdir).resolve()
    for mesh in spec.meshes:
        if mesh.file:
            p = Path(mesh.file)
            candidate = p.resolve() if p.is_absolute() else (mesh_base_dir / p).resolve()
            if candidate.is_file():
                resolved_meshes[mesh.name] = candidate
                resolved_meshes[mesh.file] = candidate

    baseline_xml = canonical_xml(spec, fallback_xml=fallback_source_xml)

    return LoadedModel(
        spec=spec,
        input_path=path,
        source_dir=source_dir,
        model_format=model_format,
        sha256=sha256,
        baseline_xml=baseline_xml,
        urdf_continuous_joints=continuous_joints,
        urdf_floating_joints=floating_joints,
        urdf_limits=urdf_limits,
        resolved_mesh_paths=resolved_meshes,
        dropped_unsupported_visual_meshes=dropped_visuals,
    )


def canonical_xml(spec: mujoco.MjSpec, fallback_xml: str | None = None) -> str:
    """Serialize MjSpec via spec.copy().to_xml() to deterministic pretty-printed XML text."""
    try:
        raw_xml = spec.copy().to_xml()
    except Exception:
        if fallback_xml is None:
            raise
        raw_xml = fallback_xml
    try:
        elem = ET.fromstring(raw_xml)
        ET.indent(elem, space="  ")
        return ET.tostring(elem, encoding="unicode") + "\n"
    except ET.ParseError:
        return raw_xml
