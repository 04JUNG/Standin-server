"""
FastAPI 레이어 — 도원의 Python 추론 서버.

경계: [앱 서버 팀] --HTTP--> [이 서비스]  (문서화된 OpenAPI 계약 = /docs)
  POST /analyze         멀티파트 PNG 러프 컷 → CutResult(JSON)
  POST /semantic-search 직접 문장 → 기존 전신 포즈 후보(이미지·VLM 호출 없음)
  POST /refine          선택 포즈 → 조정 BVH + 매칭 시점 preview(JSON 인라인,
                        converter의 V3.2.5 FBX 남성 모델 렌더 = 후보 썸네일과 동일)
  GET  /pose/{id}/bvh   후보 pose_id → 라이브러리 BVH 파일(동원 내보내기 팀이 소비)
  GET  /healthz         기동 확인

성능 원칙:
  · 인덱스/모델은 lifespan에서 1회 로드(요청마다 X).
  · /analyze는 `def`(동기)로 두어 FastAPI가 threadpool에서 실행 → 블로킹 포즈추론이
    이벤트 루프를 막지 않게 한다(VLM은 I/O라 async 이득이 있으나, MVP는 이 방식이 가장 단순·안전).
"""
from __future__ import annotations

from .body_models import validated_body_sidecar

import base64
import gc
import hashlib
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from copy import deepcopy
from typing import Annotated, Optional

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from src.hand_shapes import default_hands
from src.hand_catalog import (
    build_catalog as build_hand_catalog,
    thumbnail_etag as hand_thumbnail_etag,
    thumbnail_path as hand_thumbnail_path,
)
from src.config import CFG
from src.bvh import parse_bvh
from src.logging_setup import (configure_logging, log_error, log_info,
                               log_warn, request_id_var)
from src import notify as alerts
from src.ops_metrics import COLLECTOR, TASK_ID
from src.pipeline import Pipeline
from src import analysis_progress as progress
from src.pose_rescue import parse_rescue_request
from src.library import build_synthetic_index
from src.library_manifest import (MANIFEST_NAME, LibraryManifestError,
                                  resolve_library_identity)
from src.library_source import ensure_library
from src.pose_model_source import PoseModelFetchError, ensure_pose_model
from src.refine import (REFINE_CODE_VERSION, REFINE_V2_CODE_VERSION,
                        refine_bvh)
from src.experimental.body_matching.integrated import VERSION as INTEGRATED_BODY_VERSION
from src.refine_policy import structural_refine_allowed
from src.refine_v3_runtime import capabilities as refine_v3_capabilities
from src.refine_projection import ProjectionDomainError, VERSION as REFINE_PROJECTION_VERSION
from src.pose_catalog import build_catalog, folders as pose_catalog_folders, page as pose_catalog_page
from src.pose_quarantine import (load_pose_quarantine, pose_quarantine_sha256,
                                 quarantine_record)
from src.repo import (FEATURE_VERSION, build_db, load_entries,
                      get_bvh_path, get_pose_meta)
from src.thumbnails import THUMBNAIL_VIEWS, find_thumbnail, thumbnail_url
from src.thumbnail_renderer import render_bvh_thumbnail
from src.refine_thumbnail import (
    RefineThumbnailRenderer,
    ThumbnailSource,
    build_refine_thumbnail_renderer,
)
from src.tracing import capture_trace, span
from src.search_computation import share_search_computation
from src.vlm.client import VLMUnavailable
from src.runtime_guard import (
    MockBackendError,
    actual_backend_names,
    ensure_production_backends,
)
from api.models import (CutResultOut, PersonOut, CandidateOut, SkeletonOut,
                        SemanticCandidateOut,
                        ImageInfoOut, InferenceMetadataOut,
                        RefineRequest, RefineResponse, RefineThumbnailOut,
                        ExportOrderRequest, ExportOrder, ExportItem)
from api.candidate_presentation import candidate_camera, refine_in_camera
from api.semantic_text import SemanticTextRequest, SemanticTextResponse, search_text, semantic_text_ready
from api.pose_presentation import PreviewAssetOut, build_pose_presentation
from api.hand_skin_middleware import HandSkinMiddleware

# uvicorn이 자기 로깅을 세운 뒤 이 모듈을 import한다. 여기서 덮어써야 로그가
# JSON 한 종류로 남는다(그대로 두면 uvicorn 형식과 우리 형식이 섞인다).
configure_logging()

DB_PATH = os.getenv("DB_PATH", "data/poses.db")
SOURCE_REVISION = (
    os.getenv("SOURCE_REVISION")
    or os.getenv("GIT_SHA")
    or CFG.deployment_version
)

STATE: dict = {}


class StartupError(RuntimeError):
    """설정이 잘못돼 안전하게 서비스할 수 없다. 기동을 중단한다."""


def _ensure_db():
    """포즈 라이브러리를 준비한다.

    개발과 프로덕션의 정책이 다르다.
      · 개발  — 라이브러리가 없으면 합성으로 만들어 바로 띄운다(오프라인 편의).
      · 프로덕션 — 합성으로 대체하지 않는다. 라이브러리가 없으면 기동을 실패시킨다.
        가짜 후보를 정상처럼 서빙하면 작가가 잘못된 포즈를 받고도 알 수 없다
        (CLAUDE.md §10: 구현하지 않은 것을 작동하는 것처럼 보이게 하지 않는다).
    """
    fetched = ensure_library(CFG.data_dir, DB_PATH, CFG.pose_library_uri or None)
    if fetched:
        log_info("pose_library", "포즈 라이브러리를 받았습니다",
                 source=CFG.pose_library_uri, libraryVersion=CFG.pose_library_version)

    if not os.path.exists(DB_PATH):
        if CFG.is_production:
            raise StartupError(
                f"포즈 라이브러리가 없습니다(DB_PATH={DB_PATH}). "
                "POSE_LIBRARY_URI로 번들 위치를 지정하거나 볼륨으로 마운트하세요. "
                "프로덕션에서는 합성 라이브러리로 대체하지 않습니다."
            )
        log_warn("pose_library", "라이브러리 없음 → 합성 라이브러리 생성(개발 모드)",
                 errorCode="LIBRARY_MISSING", dbPath=DB_PATH)
        build_db(build_synthetic_index(), DB_PATH)

    from src.thumbnail_overlay import ensure_thumbnail_overlay
    if ensure_thumbnail_overlay(CFG.data_dir, DB_PATH):
        log_info('pose_thumbnails', '검증한 썸네일 스타일 오버레이를 적용했습니다')
    from src.thumbnail_patch import ensure_thumbnail_patch
    if ensure_thumbnail_patch(CFG.data_dir):
        log_info('pose_thumbnails', '검증한 개별 포스터 이미지 패치를 적용했습니다')
    return load_entries(DB_PATH)


def _resolve_library_identity() -> dict:
    """번들의 library_manifest.json으로 응답에 실을 라이브러리 버전을 정한다.

    S3 key와 POSE_LIBRARY_VERSION env가 고정("v1")이라, 이것 없이는 어느 번들이 답했는지
    BFF가 알 수 없다. manifest는 poses.db와 같은 번들 루트에 있다.
      · 있고 poses.db와 맞으면 그 버전(lib-YYYYMMDD-<hash8>)을 쓴다.
      · 없으면 env를 쓴다 — manifest 없는 옛 번들로 롤백해도 기동은 된다.
      · 있는데 맞지 않으면 프로덕션은 기동을 막는다. 틀린 버전을 내보내면 전후 측정이
        엉뚱한 번들에 귀속된다. 개발은 경고 후 env로 폴백한다.
    내용 전체 해시는 배포 검증기가 업로드 전에 이미 확인하므로 여기서는 DB 해시만 본다.
    """
    root = os.path.dirname(os.path.abspath(DB_PATH))
    try:
        identity = resolve_library_identity(
            root, fallback_version=CFG.pose_library_version,
            strict=CFG.is_production, check_content=False,
        )
    except LibraryManifestError as exc:
        raise StartupError(f"{MANIFEST_NAME}이 번들과 맞지 않습니다: {exc}") from exc
    if identity.source == "env" and os.path.exists(os.path.join(root, MANIFEST_NAME)):
        log_warn("pose_library", "library manifest가 번들과 맞지 않아 env 버전을 씁니다",
                 errorCode="LIBRARY_MANIFEST_MISMATCH", libraryVersion=identity.version)
    CFG.pose_library_version = identity.version
    return identity.to_dict()


def _pose_model_version() -> str:
    """어느 추출 모델이 답했는지. 라이브러리 버전과 같은 역할을 모델 쪽에서 한다.

    예전에는 `POSE_MODEL_VERSION` env가 없으면 `runtime-default`라는 상수가 나갔다. 그
    값으로는 "모델을 바꿨더니 추출이 나아졌나"를 되짚을 수 없다 — 실제로 staging에서
    cascade가 도는 동안에도 기록에는 `runtime-default`만 남았다(2026-10-08).

    번들을 받아 왔으면 그 정체(`model_id@build_id`)를 쓴다. 없으면 적어도 어떤 변이로
    설정됐는지는 남긴다. env는 명시적 덮어쓰기로 그대로 존중한다.
    """
    override = os.getenv("POSE_MODEL_VERSION")
    if override:
        return override
    bundle = STATE.get("pose_model_bundle") or {}
    model_id, build_id = bundle.get("model_id"), bundle.get("build_id")
    if model_id and build_id:
        return f"{model_id}@{build_id}"
    if model_id:
        return str(model_id)
    return CFG.pose_model_variant


def _ensure_pose_model_bundle():
    """Provision an explicitly configured remote Human-Art bundle once."""
    if CFG.pose_model_variant not in {"cascade", "humanart-m"}:
        return None
    if not CFG.pose_model_uri:
        return None  # Existing volume/manual POSE_MODEL_MANIFEST stays valid.
    try:
        result = ensure_pose_model(
            CFG.pose_model_uri,
            CFG.pose_models_root,
            expected_model_id="humanart-m",
            total_budget_seconds=CFG.pose_model_download_budget_seconds,
        )
    except PoseModelFetchError as exc:
        raise StartupError(f"Human-Art 모델 번들 준비 실패: {exc}") from exc
    # Config is created at module import, but Pipeline/pose factory is created
    # later in lifespan.  Inject the verified local path without mutating env.
    CFG.pose_model_manifest = str(result.manifest_path)
    log_info(
        "pose_model_bundle",
        "Human-Art 모델 번들 준비 완료",
        buildId=result.build_id,
        fetched=result.fetched,
        durationMs=round(result.elapsed_seconds * 1000),
    )
    return result


def _check_backends(pipeline: Pipeline) -> None:
    """프로덕션에서 실제로 생성된 mock 백엔드로 뜨는 것을 막는다."""
    try:
        ensure_production_backends(
            pipeline,
            is_production=CFG.is_production,
            requested_vlm=CFG.vlm_provider,
            requested_pose=CFG.pose_backend,
            requested_pose_variant=CFG.pose_model_variant,
        )
    except MockBackendError as exc:
        raise StartupError(str(exc)) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        entries = _ensure_db()                      # 1회 로드
        library_identity = _resolve_library_identity()  # 응답에 실을 번들 버전
        model_bundle = _ensure_pose_model_bundle()  # S3 bundle → local manifest
        from src.search_recall_assets import ensure_recall_assets
        recall_assets = ensure_recall_assets()
        from src.fullbody_routing import build_api_pipeline
        pipeline = build_api_pipeline(entries, db_path=DB_PATH)
        _check_backends(pipeline)                   # 팩토리 폴백 후 실제 인스턴스 검사
        # production에서 converter 주소가 없으면 여기서 기동이 실패한다(옛 마네킹을
        # 조용히 서빙하지 않는다). 개발은 경고 후 마네킹으로 폴백한다.
        thumbnail_renderer = _build_thumbnail_renderer()
        recall_search = None
        if recall_assets is not None:
            from src.experimental.search_recall.engine import RecallAssets, RecallSearch
            from src.experimental.search_recall.recall_observations import _configure_pose_session
            from src.pose_humanart import HumanArtPoseModel
            fullbody = getattr(pipeline, "_fullbody_search", None)
            if (getattr(fullbody, "search_evidence", None) is None
                    or not getattr(pipeline.vlm, "single_description_call", False)):
                raise ValueError("04J-344 recall requires full-body routing and the Luna six-field profile")
            recall_search = RecallSearch(entries, Path(DB_PATH), Path(CFG.data_dir),
                                         RecallAssets.from_root(recall_assets))
            if isinstance(pipeline.pose, HumanArtPoseModel):
                _configure_pose_session(pipeline.pose.detector, threads=3)
                _configure_pose_session(pipeline.pose.pose)
                pipeline.pose._validate_live_signature()
            if fullbody.search_evidence.depth_observer is not None:
                _configure_pose_session(fullbody.search_evidence.depth_observer.model)
            for search in (fullbody, recall_search.engine):
                if search.validator is not None:
                    search.validator.warm()
    except Exception as exc:
        # 기동 실패는 컨테이너가 뜨지 않는다는 뜻이고, 그 상태에서는 앱이 더 이상
        # 아무것도 보고할 수 없다. 죽기 전에 동기로 한 번 보낸다.
        log_error("startup", "기동 실패", exc_info=True, errorCode="STARTUP_FAILED")
        alerts.notify_now(
            "P1", "STARTUP_FAILED",
            "추론 서버가 기동하지 못했습니다. 태스크가 반복 재시작합니다.",
            context={"env": CFG.app_env, "원인": type(exc).__name__, "상세": str(exc)[:300]},
        )
        raise

    actual_vlm, actual_pose = actual_backend_names(
        pipeline, CFG.vlm_provider, CFG.pose_backend
    )
    # 설정한 백엔드와 실제로 만들어진 백엔드가 다르면 조용한 폴백이다. production은
    # 위 _check_backends가 이미 막았으므로 여기 도달하면 개발 환경이다.
    if (actual_vlm, actual_pose) != (CFG.vlm_provider, CFG.pose_backend):
        log_warn("backend_fallback", "요청한 백엔드 대신 폴백으로 기동",
                 errorCode="BACKEND_FALLBACK",
                 requestedVlm=CFG.vlm_provider, actualVlm=actual_vlm,
                 requestedPose=CFG.pose_backend, actualPose=actual_pose)

    quarantine = load_pose_quarantine(CFG)      # 정책 파일 오류는 기동 시 fail-closed
    STATE["thumbnail_renderer"] = thumbnail_renderer
    STATE["quarantined_pose_count"] = len(quarantine)
    STATE["pipeline"] = pipeline
    STATE["recall_search"] = recall_search
    STATE["db_path"] = DB_PATH
    STATE["pose_library"] = library_identity
    STATE["pose_count"] = len(entries)
    STATE["quarantined_pose_count"] = len(quarantine)
    STATE["provider"] = actual_vlm
    STATE["pose_backend"] = actual_pose
    if model_bundle is not None:
        STATE["pose_model_bundle"] = {
            "model_id": model_bundle.model_id,
            "build_id": model_bundle.build_id,
            "fetched": model_bundle.fetched,
        }
    log_info("startup", "준비 완료", poseCount=len(entries), env=CFG.app_env,
             vlm=actual_vlm, pose=actual_pose, libraryVersion=CFG.pose_library_version,
             thumbnailRenderer=thumbnail_renderer.name)
    alerts.notify(
        "P3", "STARTUP",
        f"추론 서버 기동 — 포즈 {len(entries)}개, vlm={actual_vlm}, pose={actual_pose}",
        context={"env": CFG.app_env, "version": CFG.deployment_version},
    )
    # The long-lived gallery dominates generation-2 collection time. Freeze
    # only at startup, before any requests. Request objects remain collectable.
    freeze_gallery = recall_search is not None and gc.get_freeze_count() == 0
    if freeze_gallery:
        gc.collect()
        gc.freeze()
    try:
        yield
    finally:
        if freeze_gallery:
            gc.unfreeze()
        if recall_search is not None:
            recall_search.close()
        log_info("shutdown", "종료")
        STATE.clear()
        # 종료 신호 뒤에는 배치 창을 기다릴 수 없다. 버퍼에 남은 알림을 밀어낸다.
        alerts.flush()


app = FastAPI(title="Standin Pose Pipeline", version="0.2.2", lifespan=lifespan)
from src.ai_meter import metering_context
app.middleware('http')(metering_context)
app.add_middleware(HandSkinMiddleware)


def _refine_capability() -> dict:
    """평가 하네스가 v1/v2 실행 정체성을 fail-closed로 고정할 공개 정보."""
    refine_config = {
        key: value for key, value in asdict(CFG).items()
        if key.startswith("refine_") or key in {
            "distance_metric", "fallback_distance", "min_skeleton_score",
            "fallback_pos_full", "fallback_pos_reduced",
            "fallback_angle_full", "fallback_angle_reduced",
            "fallback_hybrid_full", "fallback_hybrid_reduced",
        }
    }
    code_version = (
        REFINE_V2_CODE_VERSION if CFG.refine_v2_enabled else REFINE_CODE_VERSION
    )
    identity = {
        'projection_version': REFINE_PROJECTION_VERSION,
        "code_version": code_version,
        "feature_version": FEATURE_VERSION,
        "pose_library_version": CFG.pose_library_version,
        "deployment_version": CFG.deployment_version,
        "source_revision": SOURCE_REVISION,
        "config": refine_config,
        "pose_quarantine_sha256": pose_quarantine_sha256(CFG),
    }
    config_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    # production에서 기본 aggressive인데 selector가 꺼진 구성은 안전하지 않다.
    config_valid = not (
        CFG.is_production
        and CFG.refine_v2_enabled
        and CFG.refine_default_mode == "aggressive"
        and not CFG.refine_v25_selector_enabled
    )
    return {
        "refine_v3": refine_v3_capabilities(),
        "enabled": bool(CFG.refine_enabled),
        "v2_enabled": bool(CFG.refine_v2_enabled),
        "torso_enabled": bool(CFG.refine_v2_torso_enabled),
        "default_mode": (
            CFG.refine_default_mode if CFG.refine_v2_enabled else "conservative"
        ),
        "selector_enabled": bool(
            CFG.refine_v2_enabled and CFG.refine_v25_selector_enabled
        ),
        "config_valid": bool(config_valid),
        "pose_quarantine_sha256": pose_quarantine_sha256(CFG),
        "code_version": code_version,
        "supported_modes": (
            ["conservative", "aggressive"]
            if CFG.refine_v2_enabled else ["conservative"]
        ),
        "config_sha256": config_sha256,
        "config": refine_config,
        "feature_version": FEATURE_VERSION,
        "pose_library_version": CFG.pose_library_version,
        "deployment_version": CFG.deployment_version,
        "source_revision": SOURCE_REVISION,
        "pose_quarantine_sha256": identity["pose_quarantine_sha256"],
    }


# BFF가 붙여 보내는 요청 ID. 로그 주입을 막기 위해 형식을 검사하고, 어긋나면 새로 만든다.
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _route_pattern(request: Request) -> str:
    """라우트 **패턴**(`/pose/{pose_id}/bvh`)을 돌려준다.

    실제 경로를 쓰면 pose_id마다 다른 값이 되어 집계 카디널리티가 터진다.
    라우팅이 안 된 요청(404)은 경로 자체가 임의 값이므로 남기지 않는다.
    """
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


@app.middleware("http")
async def request_context(request: Request, call_next):
    """요청마다 requestId를 잡고, 끝날 때 http_request 한 줄을 남긴다.

    BFF가 `X-Request-Id`를 넘겨주므로 두 서비스의 로그가 같은 값으로 이어진다
    (마스터독스 「관측성」 §4). 응답 헤더로 되돌려주어 호출측도 확인할 수 있게 한다.
    """
    incoming = request.headers.get("X-Request-Id", "")
    request_id = incoming if _REQUEST_ID_RE.match(incoming) else f"req_{uuid.uuid4()}"
    token = request_id_var.set(request_id)
    started = time.monotonic()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            route = _route_pattern(request)
            log_error("unhandled_error", "처리되지 않은 예외", exc_info=True,
                      route=route, method=request.method, errorCode="INTERNAL_ERROR")
            alerts.notify(
                "P2", "UNHANDLED_ERROR",
                f"{request.method} {route} 처리 중 예외가 발생했습니다.",
                key=f"P2:unhandled:{route}",
                context={"예외": type(exc).__name__},
            )
            # HTTPException이 아닌 예외는 여기까지 온다. 계약대로 JSON으로 답한다.
            response = JSONResponse(status_code=500, content={"detail": "internal error"})

        duration_ms = round((time.monotonic() - started) * 1000)
        response.headers["X-Request-Id"] = request_id
        route = _route_pattern(request)
        # 헬스체크는 30초마다 온다. 정상 응답까지 남기면 로그의 대부분이 healthz가 된다.
        error_code = (f"HTTP_{response.status_code}"
                      if response.status_code >= 400 else None)
        if route != "/healthz" or response.status_code != 200:
            emit = log_warn if response.status_code >= 500 else log_info
            emit("http_request", "",
                 route=route, method=request.method,
                 status=response.status_code, durationMs=duration_ms,
                 errorCode=error_code)
        # 로그와 같은 자리에서 지표도 센다. 두 곳에서 세면 반드시 어긋난다(계획 3단계).
        # 지표에는 healthz도 넣는다 — 로그는 시끄러워서 뺐지만 가용성 계산에는 필요하다.
        COLLECTOR.record(time.time(), response.status_code, duration_ms,
                         route=route, error_code=error_code)
        return response
    finally:
        request_id_var.reset(token)


@app.post("/semantic-search", response_model=SemanticTextResponse,
          responses={503: {"model": SemanticTextResponse}, 500: {"model": SemanticTextResponse}})
def semantic_search_route(req: SemanticTextRequest):
    status, result = search_text(req, STATE.get("pipeline"), STATE.get("pose_library"))
    # Never log the sentence, parsed concepts or full backend exception text.
    log_info("semantic_search", status=result.status, httpStatus=status,
             candidateCount=len(result.candidates), backend=result.backend,
             elapsedMs=round(result.elapsed_ms, 2))
    return JSONResponse(status_code=status, content=result.model_dump())


@app.get("/healthz")
def healthz():
    # 라이브러리가 비면 후보를 하나도 못 내므로 healthy로 보고하지 않는다.
    # Compose가 이 응답으로 컨테이너 상태를 확인한다.
    pose_count = STATE.get("pose_count", 0)
    capability = _refine_capability()
    ok = "pipeline" in STATE and pose_count > 0 and capability["config_valid"]
    engine = getattr(STATE.get('pipeline'), '_fullbody_search', None)
    camera = getattr(engine, 'camera', None)
    body = {
        "ok": ok,
        "pose_search_profile": "recall-90-v1" if STATE.get("recall_search") is not None else None,
        "env": CFG.app_env,
        "provider": STATE.get("provider", CFG.vlm_provider),
        "pose_backend": STATE.get("pose_backend", CFG.pose_backend),
        "pose_count": pose_count,
        "quarantined_pose_count": STATE.get("quarantined_pose_count", 0),
        # 어느 번들이 떠 있는지: version·source(manifest|env)·content_sha256·db_sha256
        "pose_library": STATE.get("pose_library"),
        "semantic_text": {"ready": semantic_text_ready(STATE.get("pipeline"))},
        # Actual initialized engine, not an environment flag. No model API call.
        "dynamic_routing": {
            "enabled": engine is not None,
            "camera_count": len(getattr(camera, 'cameras', [])),
            "camera_pose_count": len(getattr(camera, 'pose_ids', [])),
            "semantic_backend": getattr(getattr(engine, 'semantic', None), 'backend', None),
            "hand_skin_screen_required": getattr(engine, 'hand_skin_gate', None) is not None,
            "ranking": getattr(engine, 'ranking', None),
            "semantic_weight": getattr(engine, 'semantic_weight', None),
            "geometry_weight": getattr(engine, 'geometry_weight', None),
        },
        "refine": capability,
        "refine_thumbnail": {
            "renderer": getattr(STATE.get("thumbnail_renderer"), "name", None),
            "configured": CFG.thumbnail_renderer,
            "format": CFG.thumbnail_format,
        },
    }
    return body if ok else Response(
        content=json.dumps(body), status_code=503, media_type="application/json"
    )


@app.get("/ops/metrics")
def ops_metrics():
    """분 단위 롤업을 그대로 내보낸다(계획 3단계). BFF가 1분마다 긁어 PostgreSQL에 넣는다.

    ⚠ 내부 전용이다. 이 서비스는 무인증이라 외부에 노출하지 않으며 Compose 내부 DNS로만
      닿는다(README의 공개 경계 원칙). 여기에 개인정보는 담지 않는다 — 카운트와
      라우트 패턴뿐이다.

    버킷을 내보낸 뒤 지우지 않는다. BFF가 쓰다 실패하면 그 분이 통째로 사라지기 때문이다.
    BFF 저장이 upsert라 같은 값을 다시 읽어도 결과가 같다.
    """
    return {"service": "inference", "taskId": TASK_ID, "buckets": COLLECTOR.snapshot()}


def _load_image(data: bytes):
    """PNG bytes → (image, w, h). PIL 없으면 원본 bytes와 기본 크기로 폴백."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return img, img.width, img.height
    except Exception:
        return data, 512, 768


class _HintImg(str):
    """mock provider용: dev에서 hint 문자열로 분석을 유도(실모델이면 무시됨)."""
    @property
    def hint(self): return str(self)


# 상류(Gemini) 혼잡으로 분석을 못 한 경우 알려 주는 재시도 간격.
# 관측된 스파이크는 수십 초~수 분 단위였다(2026-08-21). 너무 짧게 주면 붐비는 상류를
# 우리가 더 두드리게 되고, 너무 길면 이미 풀린 뒤에도 사용자를 기다리게 한다.
VLM_RETRY_AFTER_SECONDS = 30

_VLM_FAILURE_MESSAGES = {
    "billing_exhausted": "AI 분석 서비스의 결제·크레딧 확인이 필요합니다. 운영자에게 문의해 주세요.",
    "authentication_failed": "AI 분석 서비스의 인증 설정을 확인해야 합니다. 운영자에게 문의해 주세요.",
    "permission_denied": "AI 분석 서비스의 모델 접근 권한을 확인해야 합니다. 운영자에게 문의해 주세요.",
    "rate_limited": "AI 분석 요청 한도에 일시적으로 도달했습니다. 잠시 후 다시 시도해 주세요.",
    "daily_quota_exhausted": "AI 분석의 일일 사용 한도가 소진됐습니다. 한도 초기화 또는 운영자 확인이 필요합니다.",
    "upstream_unavailable": "AI 분석 서비스가 일시적으로 혼잡하거나 이용 불가 상태입니다. 잠시 후 다시 시도해 주세요.",
    "timeout": "AI 분석 응답 시간이 초과됐습니다. 잠시 후 다시 시도해 주세요.",
    "upstream_error": "AI 분석 서비스에 일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
}


def _vlm_unavailable_response(exc: VLMUnavailable) -> HTTPException:
    """상류 VLM 혼잡 → 503.

    이 번역이 없으면 Gemini의 503이 처리되지 않은 예외로 미들웨어까지 올라가 500과
    P2 UNHANDLED_ERROR 알림이 된다. 그러면 (1) 운영은 매번 "우리 버그"로 분류된 알림을
    보고, (2) BFF는 500을 INFERENCE_FAILED로 접어 사용자에게 "다른 이미지로 다시
    시도해 주세요"라고 안내한다 — 상류가 붐비는 동안에는 어떤 이미지도 실패한다.

    오류 본문은 앱 서버(BFF)가 자기 오류 봉투로 옮겨 담는다(docs/API_CONTRACT.md §7).
    """
    from math import ceil

    reason = exc.reason if exc.reason in _VLM_FAILURE_MESSAGES else "upstream_error"
    retryable = exc.retryable
    retry_after = max(VLM_RETRY_AFTER_SECONDS, ceil(exc.retry_after_seconds or 0)) if retryable else None
    message = _VLM_FAILURE_MESSAGES[reason]
    log_warn("vlm_unavailable", "상류 VLM이 응답하지 못해 분석을 중단했다",
             route="/analyze", errorCode="VLM_UNAVAILABLE",
             failureReason=reason, retryable=retryable, retryAfterSeconds=retry_after,
             upstreamStatus=exc.status, attempts=exc.attempts,
             elapsedMs=round(exc.elapsed_seconds * 1000))
    alerts.notify(
        "P2", "VLM_UNAVAILABLE",
        message,
        key=f"P2:vlm_unavailable:{reason}",
        context={"상류 상태": exc.status or "timeout", "시도": exc.attempts,
                 "원인": reason, "재시도 가능": retryable,
                 "소요(초)": round(exc.elapsed_seconds, 1),
                 "모델": CFG.openai_model if CFG.vlm_provider == "openai" else CFG.gemini_model},
    )
    return HTTPException(
        status_code=503,
        detail={
            "code": "VLM_UNAVAILABLE",
            "message": message,
            "reason": reason,
            "retryable": retryable,
            "retry_after_seconds": retry_after,
        },
        headers={"Retry-After": str(retry_after)} if retry_after is not None else {},
    )


def _routing_fields(res, index: int) -> dict:
    """라우팅이 꺼져 있으면 빈 dict → 새 필드는 기본값(빈 목록·null) 그대로."""
    routes = getattr(res, "person_routing", None) or []
    if index >= len(routes) or routes[index] is None:
        return {}
    semantic = getattr(res, "person_semantic_candidates", None) or []
    hits = semantic[index] if index < len(semantic) and semantic[index] else []
    report = routes[index].get("fullbody_search")
    presentation = None
    if report is not None:
        from src.body_scope import mesh_scope
        descriptor = res.descriptors[index]
        presentation = build_pose_presentation(report,
            person_index=index,
            output_scope=mesh_scope(descriptor.output_scope.detected),
            resolve_library=_library_preview_asset)
        previews = progress.presentation_previews(presentation)
        if previews:
            progress.emit(person=dict(personIndex=index, candidates=previews))
        log_info("pose_presentation", status=presentation.status,
            searchStatus=presentation.search_status,
            libraryCount=len(presentation.library_candidates),
            reviewCount=len(presentation.review_candidates),
            generatedCount=len(presentation.generated_candidates),
            issues=",".join(presentation.issues) or None)
    return {
        "search_routing": routes[index],
        "dynamic_search": report,
        "pose_presentation": presentation,
        "semantic_candidates": [SemanticCandidateOut(**hit) for hit in hits],
    }


def _library_preview_asset(pose_id: str):
    """Same lookup/quarantine policy as download; bind viewer bytes, not export."""
    from pathlib import Path
    from urllib.parse import quote
    import sqlite3
    try:
        response = get_pose_bvh(pose_id)
        with Path(response.path).open("rb") as stream:
            data = stream.read(8_000_001)
        if not data or len(data) > 8_000_000:
            raise ValueError("preview_asset_size")
        # The search index and registry must refer to the same BVH bytes.
        engine = getattr(STATE.get("pipeline"), "_fullbody_search", None)
        expected = getattr(getattr(engine, "camera", None), "hashes", {}).get(pose_id)
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and expected != digest:
            raise ValueError("preview_asset_changed")
        thumb = thumbnail_url(CFG.data_dir, pose_id, "front")
        return PreviewAssetOut(transport="library_bvh",
            bvh_url=f"/pose/{quote(pose_id, safe='')}/bvh", bvh_sha256=digest,
            library_lookup_supported=True, thumbnail_url=thumb,
            thumbnail_view="front" if thumb else None)
    except (HTTPException, KeyError, sqlite3.Error) as exc:
        raise ValueError("preview_asset_unavailable") from exc


@app.post("/analyze", response_model=CutResultOut)
def analyze(file: UploadFile = File(...), hint: str = Form(default=""),
            rescue: Annotated[str, Form()] = "",
            response: Response = None, request: Request = None):
    if request is not None and "application/x-ndjson" in request.headers.get("accept", ""):
        from .analysis_stream import stream_analysis
        # UploadFile closes after the endpoint returns; own its bytes for the stream.
        from starlette.datastructures import UploadFile as OwnedUpload
        owned = OwnedUpload(io.BytesIO(file.file.read()), filename=file.filename)
        def run(on_fallback):
            try:
                return _analyze(owned, hint, rescue, on_fallback=on_fallback)
            finally:
                owned.file.close()
        return stream_analysis(run)
    return _analyze(file, hint, rescue, response)


def _pose_observation_fields(desc):
    skel = desc.skeleton
    raw_scores = None
    if desc.raw_scores is not None:
        raw = np.asarray(desc.raw_scores, dtype=float).reshape(-1)
        if raw.shape == (17,) and np.isfinite(raw).all():
            raw_scores = raw.tolist()
    return dict(
        box=[float(value) for value in desc.box.as_list()] if desc.box else None,
        keypoints=np.asarray(skel.keypoints, dtype=float).reshape(-1, 2).tolist()
                  if skel is not None else None,
        raw_scores=raw_scores,
        lower_body_observed=bool(desc.lower_body_observed),
        quality_trace=desc.quality_trace,
    )


@share_search_computation()
def _analyze(file, hint="", rescue="", response=None, *, on_fallback=None):
    # No worker is started unless a full-body search schedules extraction.
    # Always join it before the request context (or a failed cut) goes away.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="recall-input") as worker:
        return _analyze_cut(file, hint, rescue, response, on_fallback, worker)


def _analyze_cut(file, hint, rescue, response, on_fallback, worker):
    try:
        rescue_request = parse_rescue_request(rescue)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_rescue_selector",
                "message": str(exc),
            },
        ) from exc
    data = file.file.read()
    image, w, h = _load_image(data)
    # dev 편의: mock provider일 때만 hint를 이미지 대용으로 사용
    if CFG.vlm_provider == "mock" and hint:
        image = _HintImg(hint)

    pipe: Pipeline = STATE["pipeline"]
    recall_search = STATE.get("recall_search")
    pending_observations = None
    preview = None

    def extract_observations(inputs):
        with span("recall_observations"):
            try:
                return recall_search.extract_observations(data, inputs)
            except Exception as exc:
                # rerank can retry extraction from the completed cut.
                log_warn("recall_observations", status="deferred", errorType=type(exc).__name__)
                return None

    def prepare_search_observations(people, *, speculative=False):
        nonlocal pending_observations, preview
        # The pipeline may still update quality_trace while searching.
        inputs = [dict(index=index, **deepcopy(_pose_observation_fields(desc)))
                  for index, desc in people]
        # Only input fields consumed by the crop models can affect extraction.
        keys = [(item["index"], item["box"], item["keypoints"], item["raw_scores"],
                 item["lower_body_observed"], item["quality_trace"].get("search_valid_joint_mask"))
                for item in inputs]
        if speculative:
            preview = keys, worker.submit(copy_context().run, extract_observations, inputs)
            return
        if preview is not None and preview[0] == keys:
            pending_observations = preview[1]
            return
        if preview is not None:
            preview[1].cancel()
        pending_observations = worker.submit(copy_context().run, extract_observations, inputs)

    options = (dict(prepare_search_observations=prepare_search_observations)
               if recall_search is not None else {})
    with capture_trace() as timing:
        with span("pipeline_total"):
            try:
                res = pipe.process_cut(
                    image, w, h, rescue_request=rescue_request, **options,
                )
            except VLMUnavailable as exc:
                raise _vlm_unavailable_response(exc) from exc
    if response is not None:
        response.headers["Server-Timing"] = timing.server_timing()
        response.headers["X-Standin-Timing-Kind"] = "live-server-stage"

    people = []
    per_person = getattr(res, "person_candidates", [])
    for i, desc in enumerate(res.descriptors):
        cands = per_person[i] if i < len(per_person) else []
        skel = desc.skeleton
        people.append(PersonOut(
            index=i,
            refine_v3=getattr(desc, "_refine_v3", None),
            refine_evidence=getattr(desc, "refine_evidence", None),
            joint_provenance=([r.to_serializable() for r in skel.joint_provenance]
                              if skel is not None and getattr(skel, "joint_provenance", None)
                              and (os.getenv("REFINE_V3_EVIDENCE_ENABLED") == "1"
                                   or os.getenv("REFINE_V3_MODE") == "shadow") else None),
            refine_candidates=[CandidateOut(**c) for c in desc.refine_candidates],
            tags=desc.tag_dict(),
            skeleton=(SkeletonOut(
                keypoints=desc.skeleton.keypoints.tolist(),
                scores=desc.skeleton.scores.tolist(),
            ) if desc.skeleton is not None else None),
            candidates=[CandidateOut(
                pose_id=c.pose_id, view=c.view.value, distance=c.distance,
                tags=c.tags, rerank_score=c.rerank_score,
                bvh_url=f"/pose/{c.pose_id}/bvh",
                thumbnail_url=thumbnail_url(CFG.data_dir, c.pose_id, c.view.value),
                camera=candidate_camera(STATE.get("db_path"), c, desc),
            ) for c in cands],
            # 이미 추출한 스켈레톤을 실어 보낸다(연산 추가 0) → /refine이 순수 함수가 된다.
            scores=np.asarray(skel.scores, dtype=float).reshape(-1).tolist()
                   if skel is not None else None,
            confidence=(res.person_confidence[i]
                        if i < len(res.person_confidence) else "low"),
            skeleton_state=desc.skeleton_state,
            skeleton_source=desc.skeleton_source,
            coverage_class=desc.coverage_class,
            slot_origin=desc.slot_origin,
            search_stability=desc.search_stability,
            distance_metric=desc.distance_metric,
            rank_distance=desc.rank_distance,
            confidence_threshold=desc.confidence_threshold,
            valid_limbs=list(desc.valid_limbs),
            refinable_limbs=list(desc.refinable_limbs),
            refine_allowed=desc.refine_allowed,
            quality_reasons=desc.quality_reasons,
            output_scope=asdict(desc.output_scope),
            person_tags=asdict(desc.person_tags),
            hands=asdict(desc.hands if desc.hands is not None else default_hands()),
            **_pose_observation_fields(desc),
            **_routing_fields(res, i),
        ))
    vlm_model = (CFG.gemini_model if STATE.get("provider") == "gemini"
                 else CFG.openai_model if STATE.get("provider") == "openai"
                 else "mock")
    output = CutResultOut(
        body_matching=validated_body_sidecar(res.body_matching, people),
        route=res.route, count_confidence=res.count_confidence,
        detector_count=res.detector_count, vlm_count=res.vlm_count,
        people=people, notes=res.notes,
        vlm_tags=getattr(res, "vlm_tags", None),
        search_routing=getattr(res, "routing_summary", None),
        image=ImageInfoOut(width=w, height=h),
        inference_metadata=InferenceMetadataOut(
            deployment_version=CFG.deployment_version,
            vlm_provider=STATE.get("provider", CFG.vlm_provider),
            vlm_model=vlm_model,
            vlm_prompt_version=CFG.vlm_prompt_version,
            vlm_body_prompt_version=(INTEGRATED_BODY_VERSION if CFG.body_matching_mode != "off" and CFG.body_classification_strategy == "integrated" else None),
            pose_backend=STATE.get("pose_backend", CFG.pose_backend),
            pose_model_version=_pose_model_version(),
            pose_library_version=CFG.pose_library_version,
            pose_library_sha256=(STATE.get("pose_library") or {}).get("content_sha256"),
            feature_version=FEATURE_VERSION,
        ),
    )
    if recall_search is not None:
        from src.experimental.search_recall.verified_recall import PROFILE
        if on_fallback is not None and any(
            person.candidates or person.semantic_candidates or (
                person.pose_presentation is not None and (
                    person.pose_presentation.library_candidates
                    or person.pose_presentation.review_candidates
                )
            ) for person in people
        ):
            on_fallback(output.model_dump(mode="json"))
        extracted = pending_observations.result() if pending_observations is not None else None
        updated = recall_search.rerank(data, output.model_dump(mode="json"), extracted=extracted)
        updated["inference_metadata"]["pose_search_profile"] = PROFILE
        output = CutResultOut.model_validate(updated)
    progress.finish(search_pending=recall_search is not None)
    return output


@app.get("/pose/{pose_id}/bvh")
def get_pose_bvh(pose_id: str):
    """동원 핸드오프: 선택된 후보의 라이브러리 BVH 원본을 그대로 반환.
    CSP용 미러링/축 보정은 이 서비스가 아니라 동원의 내보내기 단계가 담당(결정 문서 참조)."""
    quarantine = quarantine_record(pose_id, CFG)
    if quarantine is not None:
        raise HTTPException(
            409,
            f"pose_quarantined: {pose_id}; select the next Top-K candidate "
            f"({quarantine['reason']})",
        )
    path = get_bvh_path(STATE["db_path"], pose_id)
    if not path:
        raise HTTPException(404, f"unknown pose_id: {pose_id}")
    if not os.path.exists(path):
        # 합성 단계: 실제 BVH 파일이 아직 없음 → 계약 확인용 플레이스홀더
        raise HTTPException(
            409, f"pose '{pose_id}' 등록됨(경로={path})이나 BVH 파일 미존재. "
                 f"실 라이브러리 빌드 전 단계.")
    return FileResponse(path, media_type="application/octet-stream",
                        filename=f"{pose_id}.bvh")


def _pose_catalog():
    """라이브러리 목록. Pipeline이 바뀌면(번들 교체·재기동) 다시 만든다."""
    pipeline = STATE.get("pipeline")
    if pipeline is None:
        raise HTTPException(503, "library is not loaded")
    cached = STATE.get("pose_catalog")
    if cached is None or cached[0] is not pipeline:
        cached = (pipeline, build_catalog(pipeline.entries))
        STATE["pose_catalog"] = cached
    return cached[1]


@app.get("/poses/folders")
def get_pose_folders():
    """포즈 라이브러리의 출처별·분류별 폴더와 포즈 수(관리자 모아 보기)."""
    return pose_catalog_folders(_pose_catalog())


@app.get("/poses")
def list_poses(source: str = "", category: str = "", q: str = "", cursor: str = "", limit: int = 48):
    """포즈 라이브러리 한 페이지. 검색이 쓰는 목록 그대로라 격리된 포즈는 나오지 않는다."""
    if limit < 1 or limit > 96:
        raise HTTPException(400, "limit must be between 1 and 96")
    return pose_catalog_page(_pose_catalog(), source=source or None, category=category or None,
                             query=q or None, cursor=cursor or None, limit=limit)


@app.get("/pose-poster-template/{scope}")
def get_pose_poster_template(scope: str):
    """Shared approved human mesh; never starts conversion or grants export."""
    from src.human_reference import read_template
    try:
        data, response_headers = read_template(Path(CFG.data_dir) / "human-templates", scope)
    except (ValueError, OSError):
        raise HTTPException(404, "human reference unavailable")
    return Response(data, headers=response_headers)


@app.get("/pose/{pose_id}/poster")
def get_pose_poster(pose_id: str, source_sha256: str, scope: str = "full",
                    variant: str | None = None, view: str = "yaw_000"):
    """Read-only canonical reference; never queues a live model conversion."""
    from src.pose_posters import poster, headers as poster_headers, digest
    response = get_pose_bvh(pose_id)  # Existing registration and quarantine guards.
    if Path(response.path).stat().st_size > 2_000_000:
        raise HTTPException(404, "poster unavailable")
    source = Path(response.path).read_bytes()
    if digest(source) != source_sha256:
        raise HTTPException(409, "poster source changed")
    if variant is not None:
        from src.rough_posters import VARIANT, rough_poster
        from src.directional_posters import VIEWS
        if variant != VARIANT or view not in VIEWS:
            raise HTTPException(400, "unsupported directional poster")
        try:
            image, response_headers = rough_poster(Path(CFG.data_dir), source_sha256, scope, view)
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(404, "directional poster unavailable")
        media = "image/jpeg" if image.startswith(b'\xff\xd8\xff') else "image/png"
        return Response(image, media_type=media, headers=response_headers)
    if view != "yaw_000":
        raise HTTPException(400, "directional variant required")
    from src.native_png_posters import read_native_png
    try:
        native = read_native_png(Path(CFG.data_dir), source_sha256, scope)
    except (ValueError, OSError, KeyError, TypeError):
        raise HTTPException(404, "poster unavailable")
    if native is not None:
        image, response_headers = native
        return Response(image, media_type="image/png", headers=response_headers)
    try:
        image, meta = poster(Path(CFG.data_dir) / "pose-posters", source, scope)
    except (ValueError, OSError):
        raise HTTPException(404, "poster unavailable")
    return Response(image, media_type="image/png", headers=poster_headers(meta))


@app.get("/pose/{pose_id}/thumbnail")
def get_pose_thumbnail(pose_id: str, view: str, request: Request):
    """번들에 포함된 후보 시점 썸네일을 반환한다."""
    if view not in THUMBNAIL_VIEWS:
        raise HTTPException(400, f"unsupported thumbnail view: {view}")
    if get_pose_meta(STATE["db_path"], pose_id) is None:
        raise HTTPException(404, f"unknown pose_id: {pose_id}")

    path = find_thumbnail(CFG.data_dir, pose_id, view)
    if path is None:
        raise HTTPException(404, f"thumbnail not found: pose_id={pose_id}, view={view}")
    # ⚠ media_type을 하드코딩하지 않는다. 번들 썸네일이 2026-09-03부터 JPEG이고,
    #   PNG로 잘못 알려 주면 BFF가 그 값을 그대로 프록시해 클라이언트까지 전달된다.
    #   `blobToDataUrl`이 그 MIME으로 data URL을 만들기 때문에, 스니핑이 관대하지 않은
    #   WebView에서는 썸네일이 그려지지 않는다.
    #
    # ETag를 함께 준다. 썸네일 URL은 포즈·시점마다 고정인데 **내용은 번들을 갈아끼우면
    # 바뀐다**. 검증자 없이 max-age만 두면 클라이언트가 24시간 동안 옛 그림을 계속
    # 보여 준다 — 2026-09-03 번들 교체 때 실제로 그랬다(렌더가 바뀌었는데 캐시된 옛
    # 썸네일이 남아, 이미 본 포즈만 예전 그림으로 보였다).
    #
    # 파일 stat으로 만든다. 내용 해시가 더 정확하지만 요청마다 4~5 KB를 읽어야 하고,
    # 번들이 바뀌면 파일이 통째로 교체되므로 크기·mtime이면 충분하다.
    stat = path.stat()
    etag = '"%x-%x"' % (int(stat.st_mtime), stat.st_size)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={
            "ETag": etag,
            "Cache-Control": "private, max-age=86400",
        })
    return FileResponse(
        path,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        headers={
            "ETag": etag,
            "Cache-Control": "private, max-age=86400",
        },
    )


# ---- 손 라이브러리 (04J-290, docs/HAND_SELECTION_API.md) -------------------

@app.get("/hands/catalog")
def get_hand_catalog():
    """refine 화면 손 칩용 목록: 묶음·프리셋 이름·설명·썸네일 URL·라이브러리 버전.

    라이브러리는 배포 단위로만 바뀌므로 길게 캐시해도 된다. 버전이 바뀌면 sha가 바뀐다.
    """
    catalog = build_hand_catalog()
    return JSONResponse(catalog, headers={
        "Cache-Control": "private, max-age=3600",
        "ETag": f'"{catalog["library_sha256"][:32]}-{(catalog["thumbnail_revision"] or "legacy")[:32]}"',
    })


@app.get("/hands/{preset_id}/thumbnail")
def get_hand_thumbnail(preset_id: str, side: str, request: Request):
    """기본 인체 메시의 손 PNG. side는 그 인물 자신의 left/right."""
    if side not in ("left", "right"):
        raise HTTPException(400, f"unsupported side: {side}")
    path = hand_thumbnail_path(preset_id, side)
    if path is None:
        raise HTTPException(404, f"hand thumbnail not found: {preset_id} ({side})")
    etag = hand_thumbnail_etag(preset_id, side)
    headers = {"ETag": etag, "Cache-Control": "private, max-age=86400"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return FileResponse(path, media_type="image/png", headers=headers)


# ---- 포즈 미세조정 (docs/REFINE_DESIGN.md) --------------------------------
#
# handle 기반 로컬 캐시는 제거됐다(REFINE_HANDOFF §3 4단계). 같은 선택을 다시
# 눌러도 추론을 재호출하지 않는 멱등성은 BFF의 refined_artifacts PK
# (job_id, person_index, candidate_id)가 담당한다.


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_thumbnail_renderer() -> RefineThumbnailRenderer:
    """env(REFINE_THUMBNAIL_RENDERER)로 구현을 고른다.

    마네킹 경로는 모듈 전역 ``render_bvh_thumbnail``을 **호출 시점에** 찾는다 —
    테스트가 그 이름을 바꿔 끼워 렌더 실패를 흉내 내기 때문이다.
    """
    return build_refine_thumbnail_renderer(
        CFG, mannequin_render=lambda path, view: render_bvh_thumbnail(path, view),
    )


def _thumbnail_renderer() -> RefineThumbnailRenderer:
    """lifespan이 만든 렌더러. lifespan 없이 함수를 직접 부르는 테스트는 그때 만든다."""
    renderer = STATE.get("thumbnail_renderer")
    if renderer is None:
        renderer = _build_thumbnail_renderer()
        STATE["thumbnail_renderer"] = renderer
    return renderer


def _refine_thumbnail(
    *,
    view: str,
    bvh_path: Optional[str] = None,
    bvh_text: Optional[str] = None,
    pose_id: Optional[str] = None,
    refined: Optional[bool] = None,
    camera_rotation: Optional[list] = None,
) -> Optional[RefineThumbnailOut]:
    """Render the selected candidate view without persisting a refined artifact.

    후보 썸네일과 같은 렌더러(converter의 V3.2.5 FBX 남성 모델 렌더)로 그린다.
    ``refined``를 생략하면 ``bvh_text``가 있는 쪽을 조정본으로 본다.

    렌더 실패는 **오류가 아니다.** 썸네일은 확인 화면이 쓰는 부가 산출물이고 조정
    자체와 무관하다. 여기서 예외를 던지면 그림 한 장 때문에 방금 계산한 조정 결과가
    통째로 버려지고(소비자는 베이스로 전환한다) 사용자는 더 나쁜 포즈를 저장하게 된다.
    그래서 실패는 None으로 수렴시키고 로그로만 남긴다 — 화면은 후보 썸네일로 폴백한다.
    """
    # 호출측 버그(소스 둘/없음)는 여기서 즉시 터져야 한다 — 렌더 실패와 다른 이야기다.
    source = ThumbnailSource(
        view=view, bvh_path=bvh_path, bvh_text=bvh_text, pose_id=pose_id,
        refined=(bvh_text is not None) if refined is None else bool(refined),
        camera_rotation=camera_rotation,
    )
    started = time.monotonic()
    try:
        renderer = _thumbnail_renderer()
        rendered = renderer.render(source)
    except Exception:
        # 좁게 잡지 않는다. 렌더러·HTTP·PIL·파일시스템 어느 층에서 무엇이 나오든
        # 결론은 같다("그림 없음"). 예외 종류를 빠뜨리면 그때마다 refine이 통째로 실패한다.
        log_warn("refine_thumbnail_failed",
                 "최종 결과를 썸네일로 렌더하지 못해 그림 없이 응답한다",
                 route="/refine", view=view,
                 source="refined" if source.refined else "base",
                 renderer=getattr(STATE.get("thumbnail_renderer"), "name", "unbuilt"),
                 elapsedMs=round((time.monotonic() - started) * 1000.0, 1),
                 exc_info=True)
        return None

    log_info("refine_thumbnail", "preview 준비",
             route="/refine", view=view, source="refined" if source.refined else "base",
             origin=rendered.origin, renderer=rendered.renderer_version,
             mediaType=rendered.media_type, bytes=len(rendered.data),
             elapsedMs=round((time.monotonic() - started) * 1000.0, 1))
    return RefineThumbnailOut(
        view=view,
        media_type=rendered.media_type,
        data=base64.b64encode(rendered.data).decode("ascii"),
        width=rendered.width,
        height=rendered.height,
        renderer_version=rendered.renderer_version,
    )


def _effective_refine_mode(requested: Optional[str]) -> str:
    """제품 mode를 한 번만 확정한다. v2가 꺼져 있으면 항상 conservative."""
    if not CFG.refine_v2_enabled:
        return "conservative"
    return requested or CFG.refine_default_mode


@app.post("/refine", response_model=RefineResponse)
def refine(req: RefineRequest):
    """
    작가가 고른 후보 1개를 러프에 맞춰 safe aggressive 정책으로 조정한다.

    입력은 /analyze 응답을 그대로 되돌려주면 된다(러프 이미지 재전송 불필요).
    **refined=False는 오류가 아니다** — 안전 게이트가 조정을 버리고 베이스를 준 것이며,
    이 경우에도 bvh_url은 동일한 /pose/{id}/bvh다.

    조정본은 응답의 `bvh` 본문으로만 나간다. 로컬 디스크에 남기지 않으므로 롤링 배포
    중 다른 태스크가 응답해 404가 나는 경로가 없다(docs/REFINE_HANDOFF.md §3 4단계).
    같은 선택을 다시 눌러도 재계산하지 않는 멱등성은 BFF의 refined_artifacts PK
    (job_id, person_index, candidate_id)가 담당한다.
    """
    from src.refine_v3_runtime import shadow_for_request
    shadow_deadline = time.monotonic() + (max(float(CFG.refine_timeout_seconds), 0.0) or 1.0)
    effective_mode = _effective_refine_mode(req.refine_mode)
    mode_requested = req.refine_mode or "default"

    # 불량 asset은 검색에서 이미 빠지지만, 이전 cache로 고른 stale 선택은 여기서 막는다.
    quarantine = quarantine_record(req.pose_id, CFG)
    if quarantine is not None:
        raise HTTPException(
            409,
            f"pose_quarantined: {req.pose_id}; select the next Top-K candidate "
            f"({quarantine['reason']})",
        )

    meta = get_pose_meta(STATE["db_path"], req.pose_id)
    if meta is None:
        raise HTTPException(404, f"unknown pose_id: {req.pose_id}")
    base = meta["bvh_path"]
    if not base or not os.path.exists(base):
        raise HTTPException(409, f"pose '{req.pose_id}' 등록됨(경로={base})이나 BVH 파일 미존재.")
    try:
        parse_bvh(base)
    except (OSError, AssertionError, ValueError, IndexError) as exc:
        raise HTTPException(
            409, f"pose '{req.pose_id}'의 BVH를 파싱할 수 없습니다: {exc}"
        ) from exc
    if req.camera and req.camera.source_bvh_sha256 != _file_sha256(base):
        # Also validate before policy/base fallbacks, which can render a preview.
        raise HTTPException(422, "candidate camera source changed; analyze again")
    if req.camera and req.camera.version=='candidate-camera-v2' and not CFG.refine_v2_enabled:
        raise HTTPException(422, 'search camera requires refine v2; use legacy search with refine v1')

    def _base_context() -> dict:
        return {
            "base_bvh_sha256": _file_sha256(base),
            "refine_config_sha256": _refine_capability()["config_sha256"],
            "pose_library_version": CFG.pose_library_version,
            "deployment_version": CFG.deployment_version,
            "feature_version": FEATURE_VERSION,
            "source_revision": SOURCE_REVISION,
        }

    def _base_response(reason: str, *, attempted: bool = False) -> RefineResponse:
        shadow = (None if meta.get("set_id") else
                  shadow_for_request(req, base, deadline=shadow_deadline))
        return RefineResponse(
            pose_id=req.pose_id, view=req.view, refined=False,
            reason=reason, bvh_url=f"/pose/{req.pose_id}/bvh", bvh=None,
            thumbnail=_refine_thumbnail(
                view=req.view, bvh_path=base, pose_id=req.pose_id, refined=False,
                camera_rotation=req.camera.rotation if req.camera else None,
            ) if req.render_thumbnail else None,
            loss_base=None, loss_final=None, gain=None, backend="none",
            refine_version=(REFINE_V2_CODE_VERSION if CFG.refine_v2_enabled
                            else REFINE_CODE_VERSION),
            refine_outcome="reverted" if attempted else "not_attempted",
            diagnostics={
                **({"refine_v3": shadow} if shadow is not None else {}),
                "mode_requested": mode_requested,
                "mode_effective": effective_mode,
                "mode_applied": "base",
                "aggressive_attempted": False,
                "aggressive_reason": reason,
                "context": _base_context(),
            },
        )

    policy_lineage_present = bool(
        req.refine_allowed is not None
        or req.refinable_limbs is not None
        or req.lower_body_observed is not None
        or req.skeleton_state is not None
        or req.coverage_class is not None
        or req.slot_origin is not None
        or req.skeleton_source is not None
    )
    # 하체 비관측이면 정책 단계에서 먼저 다리를 닫는다(v2.5.2 fail-closed).
    effective_limbs = list(req.refinable_limbs or [])
    if req.lower_body_observed is not True:
        effective_limbs = [
            limb for limb in effective_limbs
            if limb not in {"left_leg", "right_leg"}
        ]
    policy_valid = bool(
        req.refine_allowed is True
        and structural_refine_allowed(
            skeleton_state=req.skeleton_state,
            coverage_class=req.coverage_class,
            refinable_limbs=effective_limbs,
            slot_origin=req.slot_origin,
            skeleton_source=req.skeleton_source,
        )
    )
    # policy lineage를 아예 안 보내는 legacy v1 호출은 그대로 호환된다. 한 번이라도
    # /analyze 정책 필드를 보내면 v1·v2 모두 fail-closed로 재검증한다.
    if (
        req.refine_allowed is False
        or (policy_lineage_present and not policy_valid)
        or (CFG.refine_v2_enabled and not policy_valid)
    ):
        return _base_response("skeleton_policy")

    # 얽힘 세트는 조정하지 않는다. hug_01_A/B를 각자 돌리면 두 사람이 맞물리던
    # 정합(손이 어깨에 닿는 등)이 깨지는데, BVH는 상대 위치를 안 실으므로
    # 그 깨짐을 되돌릴 방법이 없다. 세트 refine은 세트 전체를 함께 푸는 별도 과제.
    if meta.get("set_id"):
        return _base_response("entangled_set")

    timeout = max(float(CFG.refine_timeout_seconds), 0.0)
    deadline = None if timeout == 0.0 else time.monotonic() + timeout
    try:
        # out_path=None → 로컬 파일을 쓰지 않는다. selector는 내부 임시파일로 최종
        # 후보를 재검증하고, 채택본의 본문만 응답으로 나간다.
        res = refine_in_camera(refine_bvh, base, req.keypoints, req.scores, req.view,
                         camera=req.camera,
                         out_path=None, search_distance=req.search_distance,
                         # 하체 비관측이면 정책 단계에서 이미 걸러낸 목록을 넘긴다.
                         # v2는 내부에서 한 번 더 막지만, REFINE_V2_ENABLED=0으로
                         # 되돌렸을 때 v1 경로에도 같은 fail-closed가 적용돼야 한다.
                         allowed_limbs=effective_limbs,
                         lower_body_observed=req.lower_body_observed,
                         refine_mode=effective_mode, deadline=deadline)
    except ProjectionDomainError:
        return _base_response('camera_projection_invalid', attempted=True)
    except ValueError as exc:                      # 알 수 없는 view 등
        raise HTTPException(422, str(exc)) from exc
    except (OSError, AssertionError) as exc:
        raise HTTPException(409, f"refine BVH 처리 실패: {exc}") from exc

    diagnostics = dict(res.diagnostics)
    shadow = shadow_for_request(req, base, deadline=shadow_deadline)
    if shadow is not None:
        diagnostics["refine_v3"] = shadow
    diagnostics.setdefault("mode_requested", mode_requested)
    diagnostics.setdefault("mode_effective", effective_mode)
    context = diagnostics.setdefault("context", {})
    context.update({
        "gap_type": req.gap_type,
        "skeleton_state": req.skeleton_state,
        "coverage_class": req.coverage_class,
        "lower_body_observed": req.lower_body_observed is True,
        "slot_origin": req.slot_origin,
        "skeleton_source": req.skeleton_source,
        "search_stability": req.search_stability,
        "distance_metric": req.distance_metric or context.get("distance_metric"),
        "confidence_threshold": req.confidence_threshold,
        "refine_mode": effective_mode,
        **_base_context(),
    })

    # bvh_url은 refined 여부와 무관하게 항상 베이스를 가리킨다. 조정본에는 URL이
    # 없다 — 소비자는 bvh 본문을 받아 자기 저장소에 보관한다.
    return RefineResponse(
        pose_id=req.pose_id, view=req.view,
        refined=res.refined, reason=res.reason,
        bvh_url=f"/pose/{req.pose_id}/bvh",
        bvh=res.bvh_text if res.refined else None,
        thumbnail=None if not req.render_thumbnail else (
            _refine_thumbnail(
                view=req.view, bvh_text=res.bvh_text, pose_id=req.pose_id, refined=True,
                camera_rotation=req.camera.rotation if req.camera else None,
            )
            if res.refined
            else _refine_thumbnail(
                view=req.view, bvh_path=base, pose_id=req.pose_id, refined=False,
                camera_rotation=req.camera.rotation if req.camera else None,
            )
        ),
        loss_base=None if np.isnan(res.loss_base) else res.loss_base,
        loss_final=None if np.isnan(res.loss_final) else res.loss_final,
        gain=None if np.isnan(res.loss_base) else res.gain,
        backend=res.backend,
        refine_version=res.refine_version,
        refine_outcome=res.refine_outcome,
        limbs=list(res.limbs),
        limb_decisions=res.limb_decisions,
        diagnostics=diagnostics,
    )


# GET /refined/{handle}/bvh는 제거됐다(docs/REFINE_HANDOFF.md §3 4단계).
# 조정본은 POST /refine 응답의 bvh 필드로만 나가고, 보관은 소비자(BFF)가 한다.
# 추론 컨테이너의 로컬 디스크에는 아무것도 남지 않는다.


@app.post("/export-order", response_model=ExportOrder)
def export_order(req: ExportOrderRequest):
    """작가 선택 → 동원 Export 주문서. DB에서 bvh_url·set_id·tags로 강화한다.
    /analyze와 별개 계약: 여기 오는 건 'Top5 중 고른 하나'들이다."""
    db = STATE["db_path"]
    items, notes = [], []
    for sel in req.selections:
        meta = get_pose_meta(db, sel.pose_id)
        if meta is None:
            raise HTTPException(404, f"unknown pose_id: {sel.pose_id}")
        # BVH는 1인 → 선택 1개 = item 1개(1인 BVH 1개). 얽힘은 set_id로 묶어만 둔다.
        items.append(ExportItem(
            person_index=sel.person_index, pose_id=sel.pose_id,
            bvh_url=f"/pose/{sel.pose_id}/bvh", view=sel.view,
            set_id=meta["set_id"], set_role=meta["set_role"],
            tags={"shot": meta["shot"], "action": meta["action"],
                  "relationship": meta["relationship"], "view": sel.view},
        ))
    set_ids = {it.set_id for it in items if it.set_id}
    for sid in set_ids:
        notes.append(f"set_id='{sid}': 한 상호작용의 1인 BVH들 → 상대 위치는 작가가 CSP에서 조정.")
    return ExportOrder(
        cut_id=req.cut_id, source_image=req.source_image,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        items=items, notes=notes,
    )

# RC4 is independently opt-in; the existing /refine contract is unchanged.
from api.refine_release import router as release_refine_router
app.include_router(release_refine_router)
