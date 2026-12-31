"""Blender 5.2 child-process entrypoint for exactly one conversion job.

The HTTP process never imports this module through ``converter.convert``.  The
heavy Blender imports are deliberately delayed until :func:`run_job`, after a
server-created job file has been validated.
"""

from __future__ import annotations

import time
_LAB_PROCESS_ENTER = time.monotonic()
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from converter.protocol import (  # noqa: E402 - repo path is intentional
    ANKLE_POLICY_SHA256,
    APPLY_ROOT_TRANSLATION,
    EMBED_TEXTURES,
    EXPECTED_BLENDER_BUILD_HASH,
    EXPECTED_BLENDER_VERSION,
    FRAME,
    JOB_SCHEMA_VERSION,
    OUTPUT_MODE,
    RETARGET_SHA256,
    SOLVER_MANIFEST_SHA256,
    SOLVER_VERSION,
    THUMBNAIL_ENGINES,
    THUMBNAIL_MAX_RENDER_RESOLUTION,
    THUMBNAIL_MAX_RENDER_SAMPLES,
    THUMBNAIL_MIN_RENDER_RESOLUTION,
    THUMBNAIL_VIEWS,
)
from converter.thumbnail_render import (  # noqa: E402 - bpy는 함수 안에서만 import한다
    ThumbnailRenderError,
    render_artifact_view,
)
from converter.framing import FRAMING_VERSION, PREVIEW_VIEWS, validate_scope
from converter.hand_library import HandLibraryError, normalize_request as normalize_hands
from converter.hand_contact import SelectedHandContactError


class JobValidationError(ValueError):
    """The runner/worker contract is malformed or unsafe."""


class FrozenLineageError(RuntimeError):
    """A promoted frozen solver file no longer matches its approved hash."""


class ArtifactValidationError(RuntimeError):
    """The worker claimed success without producing the contracted artifact."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _absolute_path(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise JobValidationError(f"{field} must be a non-empty absolute path")
    path = Path(value)
    if not path.is_absolute():
        raise JobValidationError(f"{field} must be an absolute path")
    return path


def _inside(path: Path, root: Path, field: str) -> Path:
    resolved = path.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise JobValidationError(f"{field} must stay inside the job tempdir") from exc
    return resolved


def load_job(job_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load and fail-closed validate a server-authored job JSON file."""
    path = Path(job_path)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise JobValidationError("job path must be an existing absolute regular file")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise JobValidationError("job JSON is unreadable") from exc
    if not isinstance(raw, dict):
        raise JobValidationError("job JSON must be an object")

    required = {
        "schema_version", "conversion_id", "temp_dir", "bvh_path",
        "character_fbx", "output_path", "report_path", "character_id",
        "character_sha256", "frame", "mirror", "output_mode",
        "apply_root_translation", "embed_textures",
        "force_exact_v324", "thumbnail",
    }
    unknown = set(raw) - required - {
        "output_scope", "preview_view", "camera_rotation", "preview_model", "shape_recipe", "hands",
        "hand_contact_screen", "selected_hand_screen", "retarget_cache", "fast_scene_reset"}
    missing = required - set(raw)
    if missing or unknown:
        raise JobValidationError(
            f"job fields mismatch (missing={sorted(missing)}, unknown={sorted(unknown)})"
        )
    if raw["schema_version"] != JOB_SCHEMA_VERSION:
        raise JobValidationError("unsupported job schema_version")
    if not isinstance(raw["conversion_id"], str) or not raw["conversion_id"]:
        raise JobValidationError("conversion_id must be a non-empty string")
    if not isinstance(raw["character_id"], str) or not raw["character_id"]:
        raise JobValidationError("character_id must be a non-empty string")
    sha = raw["character_sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise JobValidationError("character_sha256 must be lowercase SHA256")
    if type(raw["frame"]) is not int or raw["frame"] != FRAME:
        raise JobValidationError(f"frame must be locked to {FRAME}")
    if type(raw["mirror"]) is not bool:
        raise JobValidationError("mirror must be boolean")
    if raw["output_mode"] != OUTPUT_MODE:
        raise JobValidationError(f"output_mode must be {OUTPUT_MODE}")
    if raw["apply_root_translation"] is not APPLY_ROOT_TRANSLATION:
        raise JobValidationError("apply_root_translation must be false")
    if raw["embed_textures"] is not EMBED_TEXTURES:
        raise JobValidationError("embed_textures must be false")
    if type(raw["force_exact_v324"]) is not bool:
        raise JobValidationError("force_exact_v324 must be boolean")
    try:
        output_scope = validate_scope(raw.get("output_scope", "full"))
    except (TypeError, ValueError) as exc:
        raise JobValidationError("invalid output_scope") from exc
    preview_view = raw.get("preview_view")
    preview_model = raw.get("preview_model", False)
    if type(preview_model) is not bool or (preview_model and (
            preview_view is not None or raw["thumbnail"] or raw["mirror"] or raw["force_exact_v324"])):
        raise JobValidationError("invalid preview_model options")
    from converter.camera import validate_rotation
    try:
        camera_rotation = validate_rotation(raw.get("camera_rotation"))
    except ValueError as exc:
        raise JobValidationError(str(exc)) from exc
    if camera_rotation is not None and ((preview_view not in (None, "front") and not preview_model) or raw["mirror"] or raw["thumbnail"]):
        raise JobValidationError("aligned output requires front preview without mirror/anatomical thumbnail")
    if camera_rotation is not None and raw["force_exact_v324"]:
        raise JobValidationError("exact V3.2.4 mode does not permit camera rotation")
    if preview_view is not None and preview_view not in PREVIEW_VIEWS:
        raise JobValidationError("invalid preview_view")
    if raw["force_exact_v324"] and output_scope != "full":
        raise JobValidationError("exact V3.2.4 mode permits full framing only")
    try:
        hands = normalize_hands(raw.get("hands"))
    except HandLibraryError as exc:
        raise JobValidationError(f"invalid hands: {exc}") from exc
    if hands is not None and raw["force_exact_v324"]:
        raise JobValidationError("exact V3.2.4 mode does not permit hand presets")
    screening = raw.get("hand_contact_screen", False)
    if type(screening) is not bool or (screening and (
            output_scope != 'full' or preview_view or preview_model or camera_rotation is not None
            or raw['thumbnail'] is not None or raw['mirror'] or raw['force_exact_v324'])):
        raise JobValidationError('hand screening requires an unframed, non-mirrored full artifact')
    selected_screening = raw.get('selected_hand_screen', False)
    if type(selected_screening) is not bool or (selected_screening and (screening or output_scope not in ('full', 'half'))):
        raise JobValidationError('selected hand screening requires a single pose containing hands')

    unresolved_temp = _absolute_path(raw["temp_dir"], "temp_dir")
    if unresolved_temp.is_symlink():
        raise JobValidationError("temp_dir must not be a symlink")
    temp_dir = unresolved_temp.resolve(strict=True)
    if not temp_dir.is_dir():
        raise JobValidationError("temp_dir must be an existing regular directory")
    if path.resolve() != _inside(path, temp_dir, "job path"):
        raise JobValidationError("job path must stay inside temp_dir")

    bvh_path = _inside(_absolute_path(raw["bvh_path"], "bvh_path"), temp_dir, "bvh_path")
    if not bvh_path.is_file() or bvh_path.is_symlink() or bvh_path.suffix.lower() != ".bvh":
        raise JobValidationError("bvh_path must be a regular .bvh file inside temp_dir")

    character = _absolute_path(raw["character_fbx"], "character_fbx").resolve(strict=True)
    if not character.is_file() or character.suffix.lower() != ".fbx":
        raise JobValidationError("character_fbx must be an existing .fbx file")

    output = _inside(_absolute_path(raw["output_path"], "output_path"), temp_dir, "output_path")
    report = _inside(_absolute_path(raw["report_path"], "report_path"), temp_dir, "report_path")
    if output.suffix.lower() != ".fbx" or report.suffix.lower() != ".json":
        raise JobValidationError("output/report extensions must be .fbx/.json")
    if output.exists() or report.exists():
        raise JobValidationError("output/report paths must not already exist")

    thumbnail = _validate_thumbnail(raw["thumbnail"], temp_dir, output, report)

    fast_reset = raw.get("fast_scene_reset", False)
    if type(fast_reset) is not bool or (fast_reset and (
            raw.get("shape_recipe") is not None or hands is None or preview_view not in (None, "front")
            or screening or raw["force_exact_v324"] or preview_model or thumbnail is not None)):
        raise JobValidationError("invalid fast scene reset options")
    base = raw.get("retarget_cache")
    if base is not None:
        if (not isinstance(base, dict) or set(base) != {"mode","fbx_path","meta_path"}
                or base["mode"] not in ("capture","reuse") or raw.get("shape_recipe") is not None
                or screening or raw["force_exact_v324"] or hands is None or preview_view not in (None, "front")
                or preview_model or thumbnail is not None):
            raise JobValidationError("invalid retarget base options")
        for key, suffix in [("fbx_path",".fbx"),("meta_path",".json")]:
            unresolved = _absolute_path(base[key],key)
            if unresolved.is_symlink(): raise JobValidationError("retarget base cannot be a symlink")
            resolved = _inside(unresolved,temp_dir,key)
            if resolved.suffix != suffix or resolved in (output,report,bvh_path,path):
                raise JobValidationError("invalid retarget base path")
            if base["mode"] == "reuse" and not resolved.is_file():
                raise JobValidationError("retarget base missing")
            if base["mode"] == "capture" and resolved.exists():
                raise JobValidationError("retarget capture must be new")
    normalized = dict(raw)
    normalized.update({
        "output_scope": output_scope,
        "preview_view": preview_view,
        "camera_rotation": camera_rotation,
        "temp_dir": str(temp_dir),
        "bvh_path": str(bvh_path),
        "character_fbx": str(character),
        "output_path": str(output),
        "report_path": str(report),
        "thumbnail": thumbnail,
        "hands": hands,
    })
    return normalized


_THUMBNAIL_FIELDS = {"view", "resolution", "samples", "engines", "output_path"}


def _validate_thumbnail(
    raw: Any, temp_dir: Path, output: Path, report: Path,
) -> dict[str, Any] | None:
    """선택 썸네일 단계의 계약. ``None``이면 변환만 한다."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise JobValidationError("thumbnail must be null or an object")
    unknown = set(raw) - _THUMBNAIL_FIELDS
    missing = _THUMBNAIL_FIELDS - set(raw)
    if missing or unknown:
        raise JobValidationError(
            "thumbnail fields mismatch "
            f"(missing={sorted(missing)}, unknown={sorted(unknown)})"
        )
    if raw["view"] not in THUMBNAIL_VIEWS:
        raise JobValidationError("thumbnail.view is not a supported anatomical view")
    resolution = raw["resolution"]
    if (
        type(resolution) is not int
        or not THUMBNAIL_MIN_RENDER_RESOLUTION <= resolution <= THUMBNAIL_MAX_RENDER_RESOLUTION
    ):
        raise JobValidationError(
            "thumbnail.resolution must be an int in "
            f"[{THUMBNAIL_MIN_RENDER_RESOLUTION}, {THUMBNAIL_MAX_RENDER_RESOLUTION}]"
        )
    samples = raw["samples"]
    if type(samples) is not int or not 1 <= samples <= THUMBNAIL_MAX_RENDER_SAMPLES:
        raise JobValidationError(
            f"thumbnail.samples must be an int in [1, {THUMBNAIL_MAX_RENDER_SAMPLES}]"
        )
    engines = raw["engines"]
    if (
        not isinstance(engines, list) or not engines
        or any(engine not in THUMBNAIL_ENGINES for engine in engines)
        or len(set(engines)) != len(engines)
    ):
        raise JobValidationError(
            f"thumbnail.engines must be a non-empty unique subset of {list(THUMBNAIL_ENGINES)}"
        )
    png = _inside(
        _absolute_path(raw["output_path"], "thumbnail.output_path"),
        temp_dir, "thumbnail.output_path",
    )
    if png.suffix.lower() != ".png":
        raise JobValidationError("thumbnail.output_path extension must be .png")
    if png in {output, report} or png.exists():
        raise JobValidationError("thumbnail.output_path must be a fresh path")
    return {
        "view": raw["view"],
        "resolution": resolution,
        "samples": samples,
        "engines": list(engines),
        "output_path": str(png),
    }


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _frozen_lineage() -> dict[str, str]:
    retarget = Path(__file__).with_name("retarget.py")
    ankle_policy = Path(__file__).with_name("ankle_policy.json")
    manifest = Path(__file__).with_name("SHA256SUMS.v325")
    actual_retarget = _sha256(retarget)
    actual_ankle = _sha256(ankle_policy)
    if actual_retarget != RETARGET_SHA256:
        raise FrozenLineageError("frozen retarget.py SHA256 mismatch")
    if actual_ankle != ANKLE_POLICY_SHA256:
        raise FrozenLineageError("frozen ankle_policy.json SHA256 mismatch")
    actual_manifest = _sha256(manifest)
    if actual_manifest != SOLVER_MANIFEST_SHA256:
        raise FrozenLineageError("frozen V3.2.5 manifest SHA256 mismatch")
    root = manifest.parent.resolve(strict=True)
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        candidate = (root / relative).resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise FrozenLineageError("solver manifest path escaped converter root") from exc
        if _sha256(candidate) != expected:
            raise FrozenLineageError(f"solver manifest mismatch: {relative}")
    return {
        "retarget_sha256": actual_retarget,
        "ankle_policy_sha256": actual_ankle,
        "solver_manifest_sha256": actual_manifest,
    }


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one validated job inside Blender and persist its report."""
    from converter.lab_timing import StageTimings
    lab_timings = StageTimings()
    with lab_timings.measure("worker_init"):
        lineage = _frozen_lineage()
        source_bvh_sha256 = _sha256(Path(job["bvh_path"]))
        from converter.convert import convert  # imports bpy only in this child process
        import bpy

        blender_version = bpy.app.version_string
        raw_build_hash = bpy.app.build_hash
        blender_build_hash = (
            raw_build_hash.decode("ascii", errors="replace")
            if isinstance(raw_build_hash, bytes) else str(raw_build_hash)
        )
        if not blender_version.startswith(EXPECTED_BLENDER_VERSION):
            raise FrozenLineageError("Blender version does not match the frozen runtime")
        if blender_build_hash != EXPECTED_BLENDER_BUILD_HASH:
            raise FrozenLineageError("Blender build hash does not match the frozen runtime")
        if _sha256(Path(job["character_fbx"])) != job["character_sha256"]:
            raise ArtifactValidationError("character artifact SHA256 changed before conversion")

    fast_reset = job.get('fast_scene_reset') is True
    if fast_reset:
        from converter.fast_scene_reset import install as install_fast_reset
        install_fast_reset()
    profiling = os.getenv('STANDIN_LAB_FIRST_ENTRY_PROFILE') == '1'
    if profiling:
        from converter.first_entry_profile import install, RECORDS
        install()

    recipe = job.get("shape_recipe")
    if recipe is not None:
        from converter.shape_bake import convert_shaped, import_full_character
        from converter import retarget as rt
        # This fresh one-job process uses the shape FBX terminal-bone policy
        # through retarget, framing and final GLB/PNG reimports.
        rt.import_character = import_full_character
        from functools import partial
        convert = partial(convert_shaped, recipe=recipe)
    base = job.get("retarget_cache")
    base_metadata = None
    if base:
        from converter.retarget_cache import binding, restore_base, capture_base, cache_key
        base_identity = binding(source_bvh_sha256, job["character_sha256"], job["character_id"], job["mirror"])
    from converter.reviewed_library import restore as restore_reviewed
    from converter.scene_catalog import lookup as lookup_scene
    # The pre-baked library already contains finger poses. Start from a clean
    # retarget for reviewed props so each grip is applied exactly once.
    scene = not job["force_exact_v324"] and lookup_scene(source_bvh_sha256, mirror=job["mirror"])
    reviewed_payload = None if scene else restore_reviewed(job)
    if reviewed_payload is not None:
        payload = reviewed_payload
    elif base and base["mode"] == "reuse":
        with lab_timings.measure("retarget_base_restore_verify"):
            payload, base_metadata = restore_base(base["fbx_path"],base["meta_path"],job["output_path"],base_identity)
    else:
        with lab_timings.measure("retarget_initial_export"):
            report = convert(
                bvh_path=job["bvh_path"],
                character_fbx=job["character_fbx"],
                out_path=job["output_path"],
                frame=FRAME,
                mirror=job["mirror"],
                output_mode=OUTPUT_MODE,
                apply_root_translation=APPLY_ROOT_TRANSLATION,
                embed_textures=EMBED_TEXTURES,
                force_exact_v324=job["force_exact_v324"],
            )
        payload = report.as_dict()
        if base and report.ok:
            with lab_timings.measure("retarget_base_capture"):
                base_metadata = capture_base(job["output_path"],payload,base_identity,base["fbx_path"],base["meta_path"])
    ok = payload.get("ok") is True
    if base_metadata:
        payload["retarget_reuse"] = {"mode":base["mode"],"key":cache_key(base_identity),
            "base_sha256":base_metadata["artifact_sha256"],"body_report_sha256":base_metadata["body_report_sha256"]}
    if recipe is not None and ok:
        payload["shape_bake"] = json.loads(Path(job["output_path"]).with_suffix(".shape.json").read_text())
    if ok and scene:
        # One ordered stage: source fingers -> explicit/default grip -> props.
        # Crops, camera transforms, PNG, GLB and FBX all consume this same file.
        from converter.scene_hand_stage import apply_hand_stage
        from converter.scene_props import bake_scene_props
        with lab_timings.measure("source_and_scene_hands"):
            hand_stage = apply_hand_stage(
                job["output_path"], job["bvh_path"], source_bvh_sha256,
                frame=FRAME, mirror=job["mirror"], selected=job.get("hands"),
                exact=job["force_exact_v324"],
            )
            payload["source_fingers"] = hand_stage["source_fingers"]
            if job.get("hands") is not None:
                payload["hands"] = hand_stage["hands"]
            payload["scene_hand_bake"] = hand_stage["scene_hand_bake"]
        with lab_timings.measure("scene_props"):
            payload["scene_props"] = bake_scene_props(
                job["output_path"], source_bvh_sha256, mirror=job["mirror"],
                force_exact_v324=job["force_exact_v324"],
                selected_hands=job.get("hands"),
                prepared_hand_defaults=hand_stage["scene_hand_defaults"],
            )
    elif ok and reviewed_payload is None and not job["force_exact_v324"]:
        if recipe is None:
            from converter.source_body import bake_source_body
            source_body = bake_source_body(job["output_path"], job["bvh_path"], frame=FRAME, mirror=job["mirror"])
            if source_body is not None:
                payload["source_body"] = source_body
        from converter.reviewed_source_fingers import bake_source_fingers
        with lab_timings.measure("source_finger_bake"):
            payload["source_fingers"] = bake_source_fingers(
                job["output_path"], job["bvh_path"], frame=FRAME,
                mirror=job["mirror"], hands=job.get("hands"),
                transfer_posed_offsets=job["thumbnail"] is None and not job.get("hand_contact_screen"),
            )
    if ok and not scene and job.get("hands") is not None:
        # 손은 몸 변환 직후, 메시 절단·카메라 회전·미리보기보다 먼저 굽는다.
        # 그래야 이후 단계가 모두 손이 적용된 실제 산출물을 다시 읽는다.
        from converter.hands import bake_hands
        with lab_timings.measure("hand_import_apply_export"):
            payload["hands"] = bake_hands(job["output_path"], job["hands"])
    if ok and not job["force_exact_v324"]:
        from converter.body_material import restore_anatomical_clay
        with lab_timings.measure("body_material"):
            payload["body_material"] = restore_anatomical_clay(job["output_path"])
    if ok and job.get('hand_contact_screen'):
        from converter.hand_contact import screen_artifact
        # AFTER hand baking, BEFORE crop/camera/preview. Screening does not
        # export or change the frozen retarget solver or delivered FBX bytes.
        payload['hand_contact_screen'] = screen_artifact(job['output_path'])
    # Additive diagnostic only. Default off; no production safety authority is
    # granted to an unsupported profile or to the existing skin-binding receipt.
    mesh_shadow = os.getenv("CONVERTER_REFINE_V3_MESH_SHADOW", "0") == "1"
    if ok and mesh_shadow:
        from converter.mesh_validation import audit_artifact
        try:
            payload["refine_v3_mesh_shadow"] = audit_artifact(job["output_path"], seconds=3.0)
        except Exception as exc:
            payload["refine_v3_mesh_shadow"] = {
                "status": "mesh_unverified", "complete_collision_certificate": False,
                "unverified_reasons": ["skin_evaluation:" + type(exc).__name__],
            }
    if ok:
        from converter.framing import process_output
        scope = job.get("output_scope", "full")
        preview_view = job.get("preview_view")
        preview_path = Path(job["temp_dir"]) / "preview.png" if preview_view else None
        payload["framing"] = process_output(
            job["output_path"], scope, preview_path=preview_path,
            view=preview_view or "front",
            camera_rotation=job.get("camera_rotation"),
            lab_timings=lab_timings,
            **({"selected_hand_screen": True} if job.get("selected_hand_screen") else {}),
        )
        payload["camera_rotation"] = job.get("camera_rotation")
        payload["output_scope"] = scope
        payload["framing_version"] = FRAMING_VERSION
        if preview_path:
            from converter.preview_style import PREVIEW_STYLE_VERSION
            payload["preview_style_version"] = PREVIEW_STYLE_VERSION
            payload["preview_view"] = preview_view
            payload["preview_sha256"] = _sha256(preview_path)
            payload["preview_size"] = preview_path.stat().st_size
    payload.update({
        "conversion_id": job["conversion_id"],
        "solver_version": SOLVER_VERSION,
        "blender_version": blender_version,
        "blender_build_hash": blender_build_hash,
        "character_id": job["character_id"],
        "character_sha256": job["character_sha256"],
        "source_bvh_sha256": source_bvh_sha256,
        **lineage,
        "force_exact_v324": job["force_exact_v324"],
    })
    output = Path(job["output_path"])
    if ok:
        if not output.is_file() or output.is_symlink() or output.stat().st_size <= 0:
            raise ArtifactValidationError(
                "converter reported success without a non-empty FBX artifact"
            )
        payload["artifact_sha256"] = _sha256(output)
        payload["artifact_size"] = output.stat().st_size
        if mesh_shadow or (not job.get("preview_view") and not job.get("preview_model") and job["thumbnail"] is None):
            # PNG/model reimports used to provide this structural check. Retain
            # it when no visual is requested, without rendering or re-exporting.
            from converter.final_artifact import validate
            payload["artifact_validation"] = validate(output, scope, payload.get("framing", {}).get("bones_preserved"))
        if job.get("preview_model"):
            from converter.framed_model import bake_final
            payload["preview_model"] = bake_final(output, Path(job["temp_dir"]) / "preview.glb", {
                "source_bvh_sha256": source_bvh_sha256,
                "character_id": job["character_id"], "character_sha256": job["character_sha256"],
                "scope": job.get("output_scope", "full"),
                **({"shape_sha256": recipe["shape_sha256"], "shape_rules": recipe["rules"]} if recipe else {}),
                "camera_rotation": job.get("camera_rotation"),
            })
        if job["thumbnail"] is not None:
            payload["thumbnail"] = _render_thumbnail(job["thumbnail"], output)
    else:
        payload["error_code"] = "conversion_rejected"
        payload["error_message"] = "converter rejected the BVH/profile mapping"
    if fast_reset:
        from converter.fast_scene_reset import receipt
        payload['scene_reset'] = receipt()
    if profiling:
        payload['lab_call_profile'] = RECORDS
        payload['lab_process_enter_monotonic'] = _LAB_PROCESS_ENTER
    if lab_timings.enabled:
        payload["lab_stage_timings"] = lab_timings.records
    return payload


def _render_thumbnail(request: dict[str, Any], artifact: Path) -> dict[str, Any]:
    """변환이 끝난 뒤 산출물 FBX를 다시 임포트해 preview PNG를 쓴다.

    변환 성공 뒤에만 돈다. 실패는 :class:`ThumbnailRenderError`로 올라가고 main이
    ``thumbnail_render_failed``로 보고한다 — 썸네일을 요청한 호출자에게 그림 없는
    성공은 의미가 없으므로 job 전체를 실패로 처리한다(FBX만 원하면 요청하지 않는다).
    """
    png = Path(request["output_path"])
    rendered = render_artifact_view(
        artifact_fbx=artifact,
        output_png=png,
        view=request["view"],
        resolution=request["resolution"],
        samples=request["samples"],
        engines=tuple(request["engines"]),
    )
    if not png.is_file() or png.is_symlink() or png.stat().st_size <= 0:
        raise ArtifactValidationError("thumbnail render reported success without a PNG")
    return {
        **rendered,
        "path": str(png),
        "sha256": _sha256(png),
        "size": png.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ))
    if len(args) != 2 or args[0] != "--job":
        print("[FAIL] usage: worker.py -- --job <absolute-job.json>", file=sys.stderr)
        return 2

    try:
        job = load_job(args[1])
    except Exception as exc:
        print(f"[FAIL] invalid job: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    report_path = Path(job["report_path"])
    try:
        payload = run_job(job)
        _write_report(report_path, payload)
        if not payload.get("ok"):
            print(f"[FAIL] conversion rejected: {job['conversion_id']}", file=sys.stderr)
            return 1
        print(f"[OK] conversion {job['conversion_id']}")
        return 0
    except Exception as exc:
        if isinstance(exc, SelectedHandContactError):
            error_code = exc.code
        elif isinstance(exc, ThumbnailRenderError):
            error_code = "thumbnail_render_failed"
        elif isinstance(exc, (FrozenLineageError, ArtifactValidationError)):
            error_code = "internal_error"
        elif isinstance(exc, (ValueError, RuntimeError)):
            error_code = "invalid_input"
        else:
            error_code = "internal_error"
        payload = {
            "ok": False,
            "conversion_id": job["conversion_id"],
            "solver_version": SOLVER_VERSION,
            "character_id": job["character_id"],
            "character_sha256": job["character_sha256"],
            "error_code": error_code,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
        }
        try:
            payload["source_bvh_sha256"] = _sha256(Path(job["bvh_path"]))
        except OSError:
            pass
        try:
            _write_report(report_path, payload)
        except Exception:
            pass
        print(f"[FAIL] conversion error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
