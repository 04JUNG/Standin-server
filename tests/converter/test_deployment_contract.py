from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def test_scene_camera_imports_from_the_converter_image_allowlist(tmp_path):
    """Catch imports that pass in the checkout but are absent from the image."""
    for line in (ROOT / "Dockerfile.converter").read_text().splitlines():
        if not line.lstrip().startswith("COPY "):
            continue
        parts = shlex.split(line, comments=True)
        if len(parts) != 3 or parts[0] != "COPY":
            continue
        source, destination = parts[1:]
        if not source.startswith("converter/") or not destination.startswith("/app/converter/"):
            continue
        target = tmp_path / destination.removeprefix("/app/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "from converter.scene import compose; from converter.scene_camera_transport import camera_binding; "
         "from converter.scene_camera import framing_recipe, configure_camera, verify_camera_recipe; "
         "assert callable(camera_binding) and callable(compose) and callable(framing_recipe) and callable(configure_camera) and callable(verify_camera_recipe)",
         str(tmp_path)],
        check=True, cwd=tmp_path, capture_output=True, text=True,
    )


def _environment(container: dict) -> dict[str, str]:
    return {item["name"]: item["value"] for item in container["environment"]}


def test_repository_forces_lf_for_converter_integrity_hashes():
    attributes = (ROOT / ".gitattributes").read_text()
    assert "* text=auto eol=lf" in attributes


def test_converter_ci_exercises_real_skin_screen_endpoint():
    workflow = (ROOT / '.github/workflows/converter-ci.yml').read_text()
    assert 'http://127.0.0.1:8001/screen-hand-contact' in workflow
    assert '--skin-screen "$ARTIFACT_ROOT/http-skin-screen.json"' in workflow
    dockerfile = (ROOT / 'Dockerfile.converter').read_text()
    assert 'COPY converter/hand_contact.py /app/converter/hand_contact.py' in dockerfile


def test_converter_ci_smokes_dual_artifact_bundle_endpoint():
    workflow = (ROOT / ".github/workflows/converter-ci.yml").read_text()
    assert "http://127.0.0.1:8001/convert-bundle" in workflow
    assert "--form artifact_kind=base" in workflow
    assert '--form "expected_bvh_sha256=$FINAL_BVH_SHA256"' in workflow
    assert '--bundle "$ARTIFACT_ROOT/http-smoke.zip"' in workflow
    assert '--bundle-headers "$ARTIFACT_ROOT/bundle-response.headers"' in workflow


def test_converter_ci_smokes_refine_thumbnail_endpoint_with_real_blender():
    """headless 컨테이너에서 EEVEE/Cycles가 실제로 그림을 쓰는지는 CI만 증명한다."""
    workflow = (ROOT / ".github/workflows/converter-ci.yml").read_text()
    assert "http://127.0.0.1:8001/render-thumbnail" in workflow
    assert "--form view=front" in workflow
    assert '--thumbnail "$ARTIFACT_ROOT/http-smoke-thumbnail.png"' in workflow
    assert '--thumbnail-headers "$ARTIFACT_ROOT/thumbnail-response.headers"' in workflow
    dockerfile = (ROOT / "Dockerfile.converter").read_text()
    assert "COPY converter/thumbnail_render.py /app/converter/thumbnail_render.py" in dockerfile
    requirements = (ROOT / "requirements-converter.txt").read_text()
    assert "Pillow==" in requirements


def test_required_pr_checks_workflow_is_not_path_filtered():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    pull_request_trigger = workflow.split("  pull_request:", 1)[1].split(
        "  push:", 1
    )[0]
    assert "paths:" not in pull_request_trigger
    assert "name: PR checks" in workflow


def test_converter_image_defines_runtime_healthcheck_and_json_logs():
    dockerfile = (ROOT / "Dockerfile.converter").read_text()
    assert "HEALTHCHECK --interval=30s" in dockerfile
    assert "http://127.0.0.1:8001/healthz" in dockerfile
    assert "CONVERTER_JSON_LOGS=1" in dockerfile
    assert "DEPLOYMENT_VERSION=$DEPLOYMENT_VERSION" in dockerfile


def test_skin_contract_cache_imports_from_the_converter_image_allowlist(tmp_path):
    for line in (ROOT / "Dockerfile.converter").read_text().splitlines():
        if not line.lstrip().startswith("COPY "):
            continue
        parts = shlex.split(line, comments=True)
        if len(parts) != 3 or parts[0] != "COPY":
            continue
        source, destination = parts[1:]
        if not source.startswith("converter_api/") or not destination.startswith("/app/converter_api/"):
            continue
        target = tmp_path / destination.removeprefix("/app/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    subprocess.run([sys.executable, "-I", "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from converter_api.skin_asset_cache import SkinAssetVerificationCache; "
        "assert callable(SkinAssetVerificationCache)", str(tmp_path)],
        check=True, cwd=tmp_path, capture_output=True, text=True)
