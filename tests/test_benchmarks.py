"""Tier 2-4 regression benchmark tests driven by benchmarks/manifest.json."""

from __future__ import annotations

import gc
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import pytest

from mjcf_doctor.pipeline import fix_model
from mjcf_doctor.types import ExitCode, FixConfig, TargetEngine

BENCHMARKS_ROOT = Path(__file__).resolve().parent.parent / "benchmarks"
MANIFEST_PATH = BENCHMARKS_ROOT / "manifest.json"
DOWNLOADS_DIR = BENCHMARKS_ROOT / "downloads"


def _discover_benchmark_entries() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.is_file() or not DOWNLOADS_DIR.is_dir():
        return []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    found: list[dict[str, Any]] = []
    for entry in manifest.get("benchmarks", []):
        ep = DOWNLOADS_DIR / str(entry["entrypoint"])
        if ep.is_file():
            found.append(entry)
    return found


_DISCOVERED = _discover_benchmark_entries()


@pytest.mark.benchmark
@pytest.mark.parametrize(
    "entry",
    _DISCOVERED if _DISCOVERED else [{"id": "none"}],
    ids=[str(e["id"]) for e in _DISCOVERED] if _DISCOVERED else ["no_downloads"],
)
def test_external_benchmark_fix_smoke_and_idempotency(
    entry: dict[str, Any], tmp_path: Path
) -> None:
    if not _DISCOVERED:
        pytest.skip("No external models found in benchmarks/downloads/. Run benchmarks/fetch.py.")

    label = str(entry["id"])
    model_path = DOWNLOADS_DIR / str(entry["entrypoint"])
    pkg_paths = {
        k: (DOWNLOADS_DIR / v).resolve() for k, v in (entry.get("package_paths") or {}).items()
    }
    run_coacd = bool(entry.get("convex_decomp", True))

    out1 = tmp_path / "pass1"
    cfg = FixConfig(
        # The optional Warp matrix runs separately from these CPU reference tests.
        target=TargetEngine.MUJOCO,
        apply={"contacts"} if label in {"so101_urdf", "unitree_go1_ros"} else set(),
        package_paths=pkg_paths,
        convex_decomp=run_coacd,
    )
    rep1 = fix_model(model_path, out_dir=out1, config=cfg)

    assert rep1.verification["reloaded"]
    assert rep1.summary.errors == 0
    assert rep1.smoke_delta is not None and rep1.smoke_delta.regressions == []
    assert rep1.smoke_after is not None and rep1.smoke_before is not None
    # Keep the threshold meaningful. Both original hand models exceed it at contact.
    if label in {"unitree_g1", "shadow_hand"}:
        for suite in (rep1.smoke_before, rep1.smoke_after):
            assert [case.case_id for case in suite.cases if not case.passed] == ["S4_JOINT_SWEEP"]
            sweep = suite.get_case("S4_JOINT_SWEEP")
            assert sweep.metrics["max_contact_qacc"] > 5000
            assert sweep.metrics["max_abs_qacc"] >= sweep.metrics["max_contact_qacc"]
        assert rep1.exit_code == ExitCode.SMOKE_FAILED
    else:
        assert rep1.exit_code == ExitCode.OK, rep1.summary
        assert rep1.smoke_after.passed == 4
    if label in {"so101_urdf", "unitree_go1_ros"}:
        assert rep1.smoke_before.passed < 4
        assert all(f.sub_id.startswith("R3") for f in rep1.findings if f.action == "fixed")
    fixed = Path(rep1.outputs.fixed_xml)
    assert all(
        not Path(e.get("file", "")).is_absolute() for e in ET.parse(fixed).findall(".//asset/mesh")
    )
    rep2 = fix_model(fixed, out_dir=tmp_path / "pass2", config=cfg)
    assert rep2.exit_code == rep1.exit_code
    assert rep2.summary.fixes_applied == 0
    assert Path(rep2.outputs.diff_patch).read_text() == ""
    renamed = tmp_path / "moved"
    shutil.move(out1, renamed)
    assert mujoco.MjModel.from_xml_path(str(renamed / fixed.name)).nbody > 1
    assert mujoco.MjModel.from_xml_path(rep2.outputs.fixed_xml).nbody > 1
    gc.collect()
