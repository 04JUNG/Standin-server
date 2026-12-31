"""전역 설정. 실제 모델/키는 환경변수로 주입하고, 없으면 mock으로 폴백한다."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

GEMINI_FLASH_LITE = "gemini-3.5-flash-lite"

# .env 자동 로드. 아래 dataclass 필드 기본값이 클래스 정의 시점에 os.getenv로
# 평가되므로, 반드시 그 '전에' 환경변수를 채워야 한다.
# python-dotenv가 없으면 조용히 건너뛴다(코어는 env 없이도 mock으로 돈다).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    """Parse boolean envs strictly so typos cannot silently flip safety flags."""
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip()
    if normalized not in {"0", "1"}:
        raise ValueError(f"{name} must be exactly '0' or '1'")
    return normalized == "1"


@dataclass
class Config:
    # --- 실행 환경 ---  "development"(기본) | "production"
    # production에서는 합성 라이브러리 폴백과 mock 백엔드를 막는다(가짜 결과 서빙 방지).
    app_env: str = os.getenv("APP_ENV", "development")

    # --- VLM ---  provider: "mock"(오프라인 기본) | "gemini" | "openai"
    vlm_provider: str = os.getenv("VLM_PROVIDER", "mock")
    # src/vlm/prompts.py의 USER_TEMPLATES 키. 모르는 값이면 VLM 클라이언트를 만들 때 기동이 멈춘다.
    vlm_prompt_version: str = os.getenv("VLM_PROMPT_VERSION", "p3-output-scope")
    # 인물별 태그를 받을지. 분석 호출과 분리된 두 번째 VLM 호출이라 켜면 비용이 는다.
    # 실패해도 분석은 그대로 나간다 — 태그만 비고(unknown), 라우팅·검색은 영향이 없다.
    vlm_person_tags: bool = os.getenv("VLM_PERSON_TAGS", "0") == "1"
    # 태그 호출 한 번의 상한. 분석 호출(기본 45초)보다 짧게 둔다 — 늦게 오는 기록용
    # 값 때문에 사용자가 기다리지 않게 한다.
    vlm_person_tags_timeout_ms: int = int(os.getenv("VLM_PERSON_TAGS_TIMEOUT_MS", "15000"))
    # --- 러프함 기반 검색 경로 분기(04J-286, docs/SEARCH_ROUTING.md) ---
    # 끄면(기본) 기존 기하 검색만 쓰던 동작과 결과가 같다. 판정 기준값은
    # src/search_routing.py::RoutingConfig.from_env의 ROUTING_* env로 바꾼다.
    search_routing_enabled: bool = _env_bool("SEARCH_ROUTING", False)
    # 관절 근거가 부족한 인물이 있을 때만 나가는 자세 설명 호출 1회의 상한.
    routing_describe_timeout_ms: int = int(os.getenv("ROUTING_DESCRIBE_TIMEOUT_MS", "15000"))
    # Includes description attempts, backoff and optional independent side review.
    routing_describe_budget_ms: int = int(os.getenv("ROUTING_DESCRIBE_BUDGET_MS", "45000"))
    # Leave time for matching/serialization before the fixed 120s analyze deadline.
    routing_describe_reserve_ms: int = int(os.getenv("ROUTING_DESCRIBE_RESERVE_MS", "15000"))
    # Multi-person descriptions: independent crops, at most two active per process.
    routing_describe_person_crops: bool = _env_bool("ROUTING_DESCRIBE_PERSON_CROPS", True)
    routing_describe_person_workers: int = int(os.getenv("ROUTING_DESCRIBE_PERSON_WORKERS", "2"))
    semantic_top_k: int = int(os.getenv("SEMANTIC_TOP_K", "5"))
    # 인물별 손 모양(04J-290). 분석과 분리된 VLM 호출이라 켜면 비용이 는다. 끄거나
    # 실패하면 손은 라이브러리 기본값(relaxed)과 기본 후보 목록으로 나간다.
    vlm_hand_shapes: bool = os.getenv("VLM_HAND_SHAPES", "0") == "1"
    vlm_hand_shapes_timeout_ms: int = int(os.getenv("VLM_HAND_SHAPES_TIMEOUT_MS", "15000"))
    gemini_model: str = os.getenv("GEMINI_MODEL", GEMINI_FLASH_LITE)
    # Gemini HTTP 호출 1회의 상한. google-genai HttpOptions.timeout 단위는 밀리초다.
    #
    # ⚠ 20초는 짧았다. 2026-08-19 프로덕션에서 관측된 Gemini 호출 3건이 전부 실패했고
    #   그중 2건이 20.0s·20.3s로 정확히 이 데드라인에 잘렸다(성공 표본 0건). 이 값을
    #   도입하기 전에는 상한이 없어 느린 호출도 결국 끝났다 — 즉 이 값이 "느리지만
    #   되던 것"을 "무조건 실패"로 바꿨다.
    #
    #   timeout에는 HTTP 상태가 없어 재시도 대상도 아니다(아래 attempts 주석 참고).
    #   그래서 데드라인에 한 번 걸리면 그 분석은 그대로 끝난다.
    gemini_request_timeout_ms: int = int(os.getenv("GEMINI_REQUEST_TIMEOUT_MS", "45000"))
    # attempts는 최초 호출을 포함한다. 429/503만 이 범위 안에서 재시도한다.
    # timeout은 재시도하지 않는다 — 끊긴 호출도 Gemini 쪽에서는 계속 생성 중일 수 있어
    # 재시도가 비용을 두 배로 쓰면서 같은 지연을 다시 겪게 만든다.
    gemini_max_attempts: int = int(os.getenv("GEMINI_MAX_ATTEMPTS", "3"))
    # VLM 단계 전체(재시도 포함)에 쓸 수 있는 시간. BFF의 분석 상한이 120초이고 그 안에서
    # 검출·포즈·검색도 끝나야 하므로, VLM이 예산을 다 먹으면 사용자는 원인을 알 수 없는
    # ANALYSIS_TIMEOUT을 받는다. 남은 예산으로 한 번 더 시도할 수 없으면 재시도를 멈춘다.
    #
    # 이 값이 없으면 timeout을 45초로 올린 순간 429/503 재시도 3회가 135초가 되어
    # BFF 상한을 넘는다.
    gemini_total_budget_seconds: float = float(os.getenv("GEMINI_TOTAL_BUDGET_SECONDS", "75"))
    # 재시도 1회에 최소한 이만큼은 줘야 의미가 있다. 예산이 이보다 적게 남으면 멈춘다.
    #
    # ⚠ 이 값이 생기기 전에는 "남은 예산 ≥ **전체 timeout(45초)**"일 때만 재시도했고,
    #   그래서 재시도가 사실상 사라져 있었다. 503은 4~35초 걸려서 돌아오므로 첫 시도만으로
    #   예산의 절반이 날아간다(2026-08-21 프로덕션 실패 4건 중 2건이 budget_exhausted였고
    #   그중 1건은 재시도를 **한 번도** 못 했다). 이제 시도 자체의 timeout을 남은 예산으로
    #   줄여 잡으므로, 짧게 한 번 더 해 보는 편이 스파이크를 넘길 확률이 높다.
    #   관측된 성공 호출은 4~29초(중앙값 ~10초)라 10초를 하한으로 둔다.
    gemini_min_attempt_seconds: float = float(os.getenv("GEMINI_MIN_ATTEMPT_SECONDS", "10"))
    gemini_retry_base_seconds: float = float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "0.5"))
    gemini_retry_max_seconds: float = float(os.getenv("GEMINI_RETRY_MAX_SECONDS", "2.0"))
    # Explicit model selection avoids silently changing cost/quality at rollout.
    openai_model: str = os.getenv("OPENAI_MODEL", "")
    openai_request_timeout_ms: int = int(os.getenv("OPENAI_REQUEST_TIMEOUT_MS", "45000"))
    openai_max_attempts: int = int(os.getenv("OPENAI_MAX_ATTEMPTS", "3"))
    openai_total_budget_seconds: float = float(os.getenv("OPENAI_TOTAL_BUDGET_SECONDS", "75"))
    openai_min_attempt_seconds: float = float(os.getenv("OPENAI_MIN_ATTEMPT_SECONDS", "10"))
    openai_retry_base_seconds: float = float(os.getenv("OPENAI_RETRY_BASE_SECONDS", "0.5"))
    openai_retry_max_seconds: float = float(os.getenv("OPENAI_RETRY_MAX_SECONDS", "2.0"))

    # Body sidecar: observe/choose one FBX without changing existing pose search.
    body_matching_mode: str = os.getenv("BODY_MATCHING_MODE", "off")
    vlm_body_thinking_level: str = os.getenv("VLM_BODY_THINKING_LEVEL", "")
    body_classification_strategy: str = os.getenv("BODY_CLASSIFICATION_STRATEGY", "legacy")
    body_integrated_review_enabled: bool = os.getenv("BODY_INTEGRATED_REVIEW_ENABLED", "1") == "1"
    body_coarse_family_review_model: str = os.getenv("BODY_COARSE_FAMILY_REVIEW_MODEL", "")
    body_coarse_catalog_path: str = os.getenv("BODY_COARSE_CATALOG_PATH", "config/body_morphology.v1.json")
    body_catalog_path: str = os.getenv("BODY_CATALOG_PATH", "config/body_catalog.v1.json")
    body_vlm_provider: str = os.getenv("BODY_VLM_PROVIDER", "mock")
    body_vlm_model: str = os.getenv("BODY_VLM_MODEL", GEMINI_FLASH_LITE)
    body_timeout_seconds: float = float(os.getenv("BODY_TIMEOUT_SECONDS", "12"))
    body_max_people: int = int(os.getenv("BODY_MAX_PEOPLE", "8"))

    # --- 검출/포즈 ---  "mock" | "rtmlib"
    pose_backend: str = os.getenv("POSE_BACKEND", "mock")
    # 배포 단위 variant. 미설정=current-X 현행 경로이며 Human-Art는 manifest와
    # 명시적인 canary stage가 모두 있어야만 초기화된다.
    pose_model_variant: str = os.getenv("POSE_MODEL_VARIANT", "current-x")
    # 원격 manifest URI가 있으면 기동 시 model/detector를 검증해 로컬에 원자 공개한
    # 뒤 pose_model_manifest를 그 로컬 경로로 채운다. 수동 볼륨 배포는 기존
    # POSE_MODEL_MANIFEST만 지정하면 된다.
    pose_model_uri: str = os.getenv("POSE_MODEL_URI", "")
    pose_models_root: str = os.getenv("POSE_MODELS_ROOT", "data/pose-models")
    # manifest + ONNX 2개 다운로드와 검증에 허용하는 전체 wall-clock 예산.
    # Compose healthcheck start_period는 current-X 초기화까지 포함해 이보다 길어야 한다.
    pose_model_download_budget_seconds: float = float(
        os.getenv("POSE_MODEL_DOWNLOAD_BUDGET_SECONDS", "300")
    )
    pose_model_manifest: str = os.getenv("POSE_MODEL_MANIFEST", "")
    pose_canary_stage: str = os.getenv("POSE_CANARY_STAGE", "off")
    pose_strict: bool = _env_bool("POSE_STRICT", False)

    # --- 검색 ---
    # 새 코드 배포 후 전신·단일 인물 검색에 적용. legacy는 즉시 롤백 스위치.
    # 부분 관측/다인물/비-pos/원본 BVH 미확보/refine v1은 기존 검색을 유지한다.
    pose_search_mode: str = os.getenv("POSE_SEARCH_MODE", "perspective")
    top_n_search: int = 20     # kNN 1차 후보 수(→ rerank 입력)
    top_k_final: int = 5       # 작가에게 보여줄 최종 후보 수
    use_rerank: bool = os.getenv("USE_RERANK", "1") == "1"

    # 같은 view면 거리에 이 값을 곱함(1 미만=우대). '필터'가 아니라 '우선순위'.
    view_priority_weight: float = 0.85

    index_path: str = os.getenv("INDEX_PATH", "data/index.pkl")

    # --- 라이브러리 프로비저닝(배포) ---
    # 이미지에 데이터를 넣을 수 없어(라이선스·용량) 기동 시 번들을 받아 푼다.
    # 예: s3://standin-assets/pose-library/v1.tar.gz  또는 https://...
    # 비어 있으면 받지 않는다 → 로컬은 data/에 직접 둔 파일을 쓴다.
    pose_library_uri: str = os.getenv("POSE_LIBRARY_URI", "")
    data_dir: str = os.getenv("DATA_DIR", "data")
    deployment_version: str = os.getenv("DEPLOYMENT_VERSION", "development")
    pose_library_version: str = os.getenv("POSE_LIBRARY_VERSION", "v1")
    # 메시 육안 QA에서 불량으로 확정된 개별 pose는 DB에서 물리 삭제하기 전에도
    # geometry 검색·BVH 다운로드·refine에서 즉시 제외한다.
    refine_pose_quarantine_path: str = os.getenv(
        "REFINE_POSE_QUARANTINE_PATH", "config/refine_pose_quarantine.v1.json"
    )

    # --- /refine 결과 썸네일 ---
    # 필드명이 refine_*가 아닌 이유: _refine_capability()가 refine_* 설정 전부를 실행
    # 정체성 해시에 넣는데, 썸네일은 조정 결과에 영향이 없으므로 그 해시에서 뺀다.
    #   converter  — converter 서비스 POST /render-thumbnail(V3.2.5 FBX 남성 모델,
    #                라이브러리 썸네일과 같은 카메라·재질). 제품 기본.
    #   mannequin  — 옛 2D 마네킹(warm-mannequin-v1). 비상 복구·오프라인 개발용.
    thumbnail_renderer: str = os.getenv("REFINE_THUMBNAIL_RENDERER", "converter")
    # 예: http://standin-converter.internal:8001  (BFF가 쓰는 converter 주소와 같다)
    thumbnail_converter_url: str = os.getenv("REFINE_THUMBNAIL_CONVERTER_URL", "")
    thumbnail_character_id: str = os.getenv(
        "REFINE_THUMBNAIL_CHARACTER_ID", "standin-master-v2"
    )
    # Shared post-retrieval budget; 15s per request, up to 10 checks per session.
    hand_skin_screen_budget_seconds: float = float(os.getenv(
        "HAND_SKIN_SCREEN_BUDGET_SECONDS", "45"
    ))
    # Opt-in; shared per-process capacity 1..5. Session work budgets still apply.
    hand_skin_screen_concurrency: int = int(os.getenv("HAND_SKIN_SCREEN_CONCURRENCY", "1"))
    # Skip library hand screening during search by default. Set 0 to re-enable it.
    hand_skin_screen_on_selection: bool = os.getenv("HAND_SKIN_SCREEN_ON_SELECTION", "0") == "1"
    # Trusted release asset only. Both values are required; default disabled.
    hand_skin_prevalidated_path: str = os.getenv("HAND_SKIN_PREVALIDATED_PATH", "")
    hand_skin_prevalidated_sha256: str = os.getenv("HAND_SKIN_PREVALIDATED_SHA256", "")
    # 변환(~3s)+렌더 한 번의 상한. 초과하면 그림 없이 응답한다(조정 결과는 유지).
    thumbnail_timeout_seconds: float = float(
        os.getenv("REFINE_THUMBNAIL_TIMEOUT_SECONDS", "20")
    )
    # 응답 thumbnail.media_type. 클라이언트가 media_type을 읽는 것을 확인하기 전까지
    # 기존 계약(image/png)을 유지한다. jpeg는 라이브러리 번들과 같은 5KB 크기.
    thumbnail_format: str = os.getenv("REFINE_THUMBNAIL_FORMAT", "png")
    # refined=false(베이스 그대로)면 converter를 부르지 않고 번들의 후보 썸네일
    # (같은 렌더러로 이미 구운 파일)을 돌려준다. 0이면 항상 converter를 부른다.
    thumbnail_reuse_library: bool = _env_bool("REFINE_THUMBNAIL_REUSE_LIBRARY", True)

    # --- 관측성(로그·알림) --- 마스터독스 「관측성 — 로그·모니터링·디스코드 알림」
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    # 장애 알림 웹훅. ⚠ URL 자체가 비밀이다 — URL을 아는 누구나 그 채널에 글을 쓸 수 있다.
    # 배포에서는 서버 전용 비밀 환경 파일에서 주입한다.
    # 비어 있으면 알림기는 조용히 no-op이다(로컬은 웹훅 없이 그대로 돈다).
    discord_webhook_alert: str = os.getenv("DISCORD_WEBHOOK_ALERT", "")   # P1
    discord_webhook_warn: str = os.getenv("DISCORD_WEBHOOK_WARN", "")     # P2
    discord_webhook_ops: str = os.getenv("DISCORD_WEBHOOK_OPS", "")       # P3
    # P1에 붙일 멘션(@here 등). 코드에 박지 않는다 — 야간 호출 정책은 팀이 정한다.
    discord_alert_mention: str = os.getenv("DISCORD_ALERT_MENTION", "")
    # 배치 창. 이 시간 안의 알림을 한 메시지로 묶어 웹훅 레이트리밋을 피한다.
    alert_flush_seconds: float = float(os.getenv("ALERT_FLUSH_SECONDS", "10"))
    # 같은 키를 다시 보내지 않는 시간. 그 사이의 재발은 세었다가 "×N"으로 보고한다.
    alert_suppress_seconds: float = float(os.getenv("ALERT_SUPPRESS_SECONDS", "300"))
    # 한 메시지에 담을 임베드 상한. 초과분은 "외 N종"으로 접는다.
    alert_max_per_flush: int = int(os.getenv("ALERT_MAX_PER_FLUSH", "5"))

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    # 검색 Top-1 거리가 이 값보다 크면 '확신 없음' → 저신뢰(얽힘·추출실패·라이브러리 공백) → 폴백.
    # 실데이터로 보정: 좋은 매칭 ~0.15, 앉기-서기 ~0.36, 추출실패 ~0.6+ 관측.
    # 검색 거리: "pos"(위치L2·기본) | "angle"(뼈 방향·비율 불변) | "hybrid"
    distance_metric: str = os.getenv("DISTANCE", "pos")
    # pos metric의 projection 전체를 NumPy 행렬로 계산한다. 0이면 기존 scalar
    # 구현으로 즉시 복구하며 후보 정책·정렬·family dedup은 동일하게 유지한다.
    position_search_vectorized: bool = _env_bool(
        "POSITION_SEARCH_VECTORIZED", True
    )
    hybrid_w: float = float(os.getenv("HYBRID_W", "0.7"))   # hybrid에서 각도 비중
    fallback_distance: float = float(os.getenv("FALLBACK_DISTANCE", "0.45"))
    # mask-aware 거리는 coverage마다 분모가 달라 raw distance를 서로 직접 비교할 수 없다.
    # 아래 값은 metric×coverage별 보정 지점이다. 아직 고정 평가셋으로 보정하지 않은
    # 환경에서는 기존 FALLBACK_DISTANCE를 호환 기본값으로 쓰되, sparse는 별도 정책으로
    # high confidence를 금지한다(docs/SKELETON_EXTRACTION_IMPROVEMENT.md §5-0).
    fallback_pos_full: float = float(os.getenv(
        "FALLBACK_POS_FULL", os.getenv("FALLBACK_DISTANCE", "0.45")))
    fallback_pos_reduced: float = float(os.getenv(
        "FALLBACK_POS_REDUCED", os.getenv("FALLBACK_DISTANCE", "0.45")))
    fallback_angle_full: float = float(os.getenv(
        "FALLBACK_ANGLE_FULL", os.getenv("FALLBACK_DISTANCE", "0.45")))
    fallback_angle_reduced: float = float(os.getenv(
        "FALLBACK_ANGLE_REDUCED", os.getenv("FALLBACK_DISTANCE", "0.45")))
    fallback_hybrid_full: float = float(os.getenv(
        "FALLBACK_HYBRID_FULL", os.getenv("FALLBACK_DISTANCE", "0.45")))
    fallback_hybrid_reduced: float = float(os.getenv(
        "FALLBACK_HYBRID_REDUCED", os.getenv("FALLBACK_DISTANCE", "0.45")))
    # 스켈레톤 평균 score가 이 값 미만이면 추출 실패로 간주.
    min_skeleton_score: float = float(os.getenv("MIN_SKELETON_SCORE", "0.2"))

    # --- 스켈레톤 추출 보완 --- docs/SKELETON_EXTRACTION_IMPROVEMENT.md
    skeleton_kpt_threshold: float = float(os.getenv("SKELETON_KPT_THRESHOLD", "0.3"))
    skeleton_torso_min_box_ratio: float = float(os.getenv(
        "SKELETON_TORSO_MIN_BOX_RATIO", "0.05"))
    # 구조 이상은 웹툰 과장을 허용하도록 넉넉한 상한을 쓰며, hard invalid가 아니라
    # crop/A-B 안정성 진단의 신호로 사용한다.
    skeleton_torso_width_ratio_max: float = float(os.getenv(
        "SKELETON_TORSO_WIDTH_RATIO_MAX", "2.50"))
    skeleton_arm_segment_ratio_max: float = float(os.getenv(
        "SKELETON_ARM_SEGMENT_RATIO_MAX", "1.80"))
    skeleton_leg_segment_ratio_max: float = float(os.getenv(
        "SKELETON_LEG_SEGMENT_RATIO_MAX", "2.50"))
    skeleton_adjacent_segment_ratio_max: float = float(os.getenv(
        "SKELETON_ADJACENT_SEGMENT_RATIO_MAX", "3.50"))
    slot_min_box_area_ratio: float = float(os.getenv("SLOT_MIN_BOX_AREA_RATIO", "0.001"))
    slot_assignment_max_cost: float = float(os.getenv("SLOT_ASSIGNMENT_MAX_COST", "0.85"))
    slot_assignment_ambiguity_margin: float = float(os.getenv(
        "SLOT_ASSIGNMENT_AMBIGUITY_MARGIN", "0.08"))
    slot_duplicate_iou: float = float(os.getenv("SLOT_DUPLICATE_IOU", "0.70"))
    # IoU만으로 중복을 판정하면 포옹처럼 실제 두 사람이 겹친 장면을 지운다.
    # 공통 body 관절의 평균 거리를 박스 대각선으로 정규화해 함께 확인한다.
    slot_duplicate_keypoint_distance: float = float(os.getenv(
        "SLOT_DUPLICATE_KEYPOINT_DISTANCE", "0.08"))
    # current-X↔Human-Art 교차 중복 제거는 별도 실측값을 사용한다. 관절 score
    # threshold는 두 모델 모두 current-X 기준(기본 0.30)을 적용해야 동일인 검출률이 유지된다.
    pose_fallback_duplicate_iou: float = float(os.getenv(
        "POSE_FALLBACK_DUPLICATE_IOU", "0.50"))
    pose_fallback_duplicate_distance: float = float(os.getenv(
        "POSE_FALLBACK_DUPLICATE_DISTANCE", "0.10"))
    slot_owner_padding: float = float(os.getenv("SLOT_OWNER_PADDING", "0.15"))
    slot_cross_owner_max_iou: float = float(os.getenv(
        "SLOT_CROSS_OWNER_MAX_IOU", "0.50"))
    slot_provisional_max_iou: float = float(os.getenv("SLOT_PROVISIONAL_MAX_IOU", "0.20"))
    # 실패 슬롯은 심각도 순으로 재시도하되 비정상 다인 컷에서 추론 수가 무한히
    # 늘지 않도록 컷당 두 번으로 제한한다. max_per_cut은 기본 예산,
    # hard_cap은 어떤 설정에서도 넘을 수 없는 절대 상한이다.
    slot_crop_max_per_cut: int = int(os.getenv("SLOT_CROP_MAX_PER_CUT", "2"))
    slot_crop_hard_cap: int = int(os.getenv("SLOT_CROP_HARD_CAP", "2"))
    slot_crop_padding: float = float(os.getenv("SLOT_CROP_PADDING", "0.20"))
    # 음수면 family overlap만 판정하고 Top-1 angle은 진단값으로만 기록한다.
    # 고정 평가셋 보정 뒤 양수로 설정하면 두 조건을 함께 게이트한다.
    slot_stability_top1_angle_max: float = float(os.getenv(
        "SLOT_STABILITY_TOP1_ANGLE_MAX", "-1"))

    def fallback_threshold(self, metric: str, coverage_class: str) -> float | None:
        """metric×coverage confidence 임계값. sparse/insufficient는 high 대상이 아니다."""
        metric = metric.lower()
        coverage_class = coverage_class.lower()
        if coverage_class not in ("full", "reduced"):
            return None
        if metric not in ("pos", "angle", "hybrid"):
            metric = "pos"
        return float(getattr(self, f"fallback_{metric}_{coverage_class}"))

    # --- 포즈 미세조정(refine) ---  docs/REFINE_DESIGN.md
    # 설계 원칙: refine은 '좋아지거나, 그대로'다. 아래 값들은 전부 그 보장을 위한 것.
    refine_enabled: bool = os.getenv("REFINE_ENABLED", "1") == "1"   # 시연 중 비상 스위치
    # 손실이 base * 이 비율보다 못 줄면 조정을 버리고 베이스를 반환.
    refine_min_gain: float = float(os.getenv("REFINE_MIN_GAIN", "0.95"))
    # 베이스 손실이 이 값 이하면 '이미 맞음' → 조정하지 않는다.
    # 0.01 ≈ 뼈당 평균 8° 오차. 러프 추출 노이즈보다 작아 조정할 실익이 없다.
    refine_min_loss: float = float(os.getenv("REFINE_MIN_LOSS", "0.01"))
    refine_max_iter: int = int(os.getenv("REFINE_MAX_ITER", "100"))
    # 베이스 정규화 강도. 클수록 덜 움직인다(=더 안전, 덜 맞음).
    refine_lambda: float = float(os.getenv("REFINE_LAMBDA", "0.05"))
    # 채널당 베이스에서 벗어날 수 있는 최대 각도(하드 바운드).
    # ⚠ 이것만으로는 '미세조정'이 보장되지 않는다 — 각도 공간의 제약은 3D 공간의
    #   제약이 아니다. 어깨에서 45°면 손목은 몸통 길이의 0.7배까지 움직인다(실측).
    #   docs/REFINE_DESIGN.md 참조.
    refine_max_delta_deg: float = float(os.getenv("REFINE_MAX_DELTA_DEG", "45"))

    # refine 후보 사지: "arms"(기본) | "all"
    # 실제로 무엇을 조정할지는 아래 관측 감도 게이트가 컷마다 판단한다.
    # P2(3D 이동량 게이트) 전에는 다리를 풀지 않는 것이 MVP 안전 기본값이다.
    refine_limbs: str = os.getenv("REFINE_LIMBS", "arms")

    # --- 관측 감도 게이트 (docs/REFINE_DESIGN.md) ---
    # "다리를 켜냐 끄냐"는 잘못된 질문이다. 다리 관측 감도는 컷마다 8배 범위로 흩어진다
    # (전신 컷에서 또렷한 다리 = 팔과 비슷, 허벅지에서 잘린 컷 = 팔의 1/10).
    # 그래서 전역 on/off 대신 **컷마다 사지별로 재서** 안 보이는 사지만 동결한다.
    refine_observability_gate: bool = os.getenv("REFINE_OBS_GATE", "1") == "1"
    # 그 컷에서 가장 잘 보이는 사지 대비 이 비율 미만이면 동결(상대 기준이라
    # 포즈·스케일에 안 휘둘린다). 실측상 위험 구간이 '팔 중앙값의 1/3 미만'이었다.
    refine_min_observability: float = float(os.getenv("REFINE_MIN_OBS", "0.34"))
    # 모든 사지가 다 안 보이는 컷에서 상대 기준만으론 못 막으므로 절대 하한도 둔다.
    refine_min_observability_abs: float = float(os.getenv("REFINE_MIN_OBS_ABS", "0.10"))

    # --- P1a: 축별 관측 감도 정규화 (docs/REFINE_DESIGN.md) ---
    # 한 관절의 회전축마다 2D에서 보이는 정도가 다르다. 잘 안 보이는 축은
    # 베이스 정규화를 강화해 전완/손·종아리/발이 공짜로 비틀리지 않게 한다.
    refine_axis_observability: bool = os.getenv("REFINE_AXIS_OBS", "1") == "1"
    # 가장 잘 보이는 축 대비 정규화 강화 배수의 상한. 기존 lambda보다 약하게
    # 만들지는 않고 [1, max] 범위에서 위험한 축만 강화한다.
    refine_axis_lambda_max_mult: float = float(
        os.getenv("REFINE_AXIS_LAMBDA_MAX_MULT", "100")
    )
    # --- P1b: 축 조합 null-space 정규화 (docs/REFINE_DESIGN.md) ---
    # P1a는 X/Y/Z 축 하나가 안 보이는 경우를 잡는다. 실제 팔 관절의 일부는
    # 각 축은 따로 보이지만 여러 축을 섞은 방향이 안 보이므로, 그 조합 방향도
    # 야코비안 SVD로 찾아 베이스에 고정한다.
    refine_svd_observability: bool = os.getenv("REFINE_SVD_OBS", "1") == "1"
    refine_svd_lambda_max_mult: float = float(
        os.getenv("REFINE_SVD_LAMBDA_MAX_MULT", "2")
    )
    # --- P2: post-solve 사지별 3D 이동량 게이트 (docs/REFINE_DESIGN.md) ---
    # 사람 눈 평가에서 유용한 큰 조정까지 폐기해 P3 검증 동안 하드 게이트는 보류한다.
    # 0이어도 이동량 진단은 limb_decisions에 계속 남는다.
    refine_move_gate: bool = os.getenv("REFINE_MOVE_GATE", "0") == "1"
    # 몸통 길이로 정규화한 사지 중간관절·말단 평균 / 말단 최대 이동량 상한.
    refine_max_move_mean: float = float(os.getenv("REFINE_MAX_MOVE_MEAN", "0.20"))
    refine_max_move_max: float = float(os.getenv("REFINE_MAX_MOVE_MAX", "0.35"))
    # --- P3a: 베이스 상대 팔-몸통 자기 충돌 게이트 (docs/REFINE_DESIGN.md) ---
    # 실 러프 probe에서 171734의 깊은 손 관통과 124629 정상 Top-5가 분리돼 기본 활성화.
    # P2는 계속 로그 전용이며 P3만 하드 게이트로 사용한다.
    refine_collision_gate: bool = os.getenv("REFINE_COLLISION_GATE", "1") == "1"
    refine_collision_torso_shoulder_scale: float = float(
        os.getenv("REFINE_COLLISION_TORSO_SHOULDER_SCALE", "0.38")
    )
    refine_collision_torso_hip_scale: float = float(
        os.getenv("REFINE_COLLISION_TORSO_HIP_SCALE", "0.45")
    )
    refine_collision_arm_radius: float = float(
        os.getenv("REFINE_COLLISION_ARM_RADIUS", "0.035")
    )
    refine_collision_hand_radius: float = float(
        os.getenv("REFINE_COLLISION_HAND_RADIUS", "0.025")
    )
    refine_collision_leg_radius: float = float(
        os.getenv("REFINE_COLLISION_LEG_RADIUS", "0.045")
    )
    refine_collision_samples: int = int(os.getenv("REFINE_COLLISION_SAMPLES", "9"))
    # 손끝 프록시 기준 171734 양성(0.055/0.090)과 124629 최대 음성(0.043)
    # 사이로 고정했다. 표본이 작으므로 실사용 로그를 계속 보정 근거로 남긴다.
    refine_collision_min_depth: float = float(
        os.getenv("REFINE_COLLISION_MIN_DEPTH", "0.05")
    )
    refine_collision_worsen_delta: float = float(
        os.getenv("REFINE_COLLISION_WORSEN_DELTA", "0.01")
    )
    # 팔꿈치·무릎이 이 각도보다 접히면 부자연 → 조정 폐기(베이스 반환).
    refine_min_bend_deg: float = float(os.getenv("REFINE_MIN_BEND_DEG", "20"))
    # REFINE_DIR(조정본 로컬 캐시)는 제거됐다. 조정본은 /refine 응답으로만 나가고
    # 보관은 BFF가 한다(docs/REFINE_HANDOFF.md §3 4단계).
    # --- Refine v2 (docs/REFINE_V2_DESIGN.md) ---------------------------
    # v2.5 safe-aggressive가 기본 제품 경로다. 비상 복구·v1 비교 실험만
    # REFINE_V2_ENABLED=0으로 명시한다.
    refine_v2_enabled: bool = os.getenv("REFINE_V2_ENABLED", "1") == "1"
    # v2의 채택 문턱은 제품 의미의 5%가 아니라 수치 노이즈만 거르는 양의 gain이다.
    refine_gain_epsilon: float = float(os.getenv("REFINE_GAIN_EPSILON", "0.0001"))
    # robust 2D endpoint + base 대비 3D 이동량의 목적함수 가중치.
    refine_v2_endpoint_weight: float = float(os.getenv(
        "REFINE_V2_ENDPOINT_WEIGHT", "0.35"))
    refine_v2_endpoint_huber_delta: float = float(os.getenv(
        "REFINE_V2_ENDPOINT_HUBER_DELTA", "0.15"))
    refine_v2_move_weight: float = float(os.getenv(
        "REFINE_V2_MOVE_WEIGHT", "0.08"))
    refine_v2_collision_weight: float = float(os.getenv(
        "REFINE_V2_COLLISION_WEIGHT", "0.10"))
    refine_v2_anatomy_weight: float = float(os.getenv(
        "REFINE_V2_ANATOMY_WEIGHT", "0.05"))
    # v2.3 C1: 얕은 손-다리 접촉은 허용하되 새로 생긴 깊은 관통은 별도
    # 낮은 상한으로 차단한다. v2.5 selector가 최종 구조 안전을 다시 확인한다.
    refine_v2_hand_leg_min_depth: float = float(os.getenv(
        "REFINE_V2_HAND_LEG_MIN_DEPTH", "0.01"))
    refine_v2_hand_leg_worsen_delta: float = float(os.getenv(
        "REFINE_V2_HAND_LEG_WORSEN_DELTA", "0.005"))
    # v2.3 C3: 양쪽 무릎·발목의 signed relative-vector 손실.
    refine_v2_lower_pair_weight: float = float(os.getenv(
        "REFINE_V2_LOWER_PAIR_WEIGHT", "0.35"))
    refine_v2_lower_pair_min_gap_delta: float = float(os.getenv(
        "REFINE_V2_LOWER_PAIR_MIN_GAP_DELTA", "0.02"))
    refine_v2_foreshortening_direction_scale: float = float(os.getenv(
        "REFINE_V2_FORESHORTENING_DIRECTION_SCALE", "0.25"))
    # v2.4 aggressive: 안전 게이트는 공유하고 pair/contact 목적만 강화한다.
    refine_v2_hand_pair_weight: float = float(os.getenv(
        "REFINE_V2_HAND_PAIR_WEIGHT", "0.80"))
    refine_v2_hand_pair_midpoint_weight: float = float(os.getenv(
        "REFINE_V2_HAND_PAIR_MIDPOINT_WEIGHT", "0.60"))
    refine_v2_hand_pair_min_gap_delta: float = float(os.getenv(
        "REFINE_V2_HAND_PAIR_MIN_GAP_DELTA", "0.02"))
    refine_v2_lap_contact_2d_threshold: float = float(os.getenv(
        "REFINE_V2_LAP_CONTACT_2D_THRESHOLD", "0.25"))
    refine_v2_lap_contact_weight: float = float(os.getenv(
        "REFINE_V2_LAP_CONTACT_WEIGHT", "1.50"))
    refine_v2_lap_contact_min_clearance: float = float(os.getenv(
        "REFINE_V2_LAP_CONTACT_MIN_CLEARANCE", "-0.003"))
    refine_v2_lap_contact_max_clearance: float = float(os.getenv(
        "REFINE_V2_LAP_CONTACT_MAX_CLEARANCE", "0.02"))
    refine_v2_aggressive_lower_pair_weight: float = float(os.getenv(
        "REFINE_V2_AGGRESSIVE_LOWER_PAIR_WEIGHT", "0.90"))
    refine_v2_ankle_counter_max_delta_deg: float = float(os.getenv(
        "REFINE_V2_ANKLE_COUNTER_MAX_DELTA_DEG", "18"))
    # v2.5.3: 단축 투시로 leg 전체 observability만 낮아진 경우, 명확한
    # one-leg extension 증거에 한해서 gate를 구조적으로 복구한다. 일반적인
    # 비대칭 하체 재구성이나 관측성 gate 전역 완화에는 쓰지 않는다.
    refine_v253_single_leg_extension_enabled: bool = os.getenv(
        "REFINE_V253_SINGLE_LEG_EXTENSION_ENABLED", "1"
    ) == "1"
    refine_v253_straight_angle_min_deg: float = float(os.getenv(
        "REFINE_V253_STRAIGHT_ANGLE_MIN_DEG", "160"))
    refine_v253_extension_delta_min_deg: float = float(os.getenv(
        "REFINE_V253_EXTENSION_DELTA_MIN_DEG", "15"))
    refine_v253_extension_delta_max_deg: float = float(os.getenv(
        "REFINE_V253_EXTENSION_DELTA_MAX_DEG", "45"))
    # 종아리 endpoint만으로는 화면상의 무릎 위치를 옮길 수 없으므로 UpLeg을
    # 기존 32°보다 작은 보조 budget 안에서만 함께 푼다.
    refine_v253_up_leg_max_delta_deg: float = float(os.getenv(
        "REFINE_V253_UP_LEG_MAX_DELTA_DEG", "18"))
    # v2 플래그 안에서는 하체가 첫 우선 과제다. 구조/coverage/관측 게이트를
    # 통과한 다리만 실제 solve 대상이 된다.
    refine_v2_lower_body: bool = os.getenv("REFINE_V2_LOWER_BODY", "1") == "1"
    # 몸통은 V2-1 검증 뒤 독립적으로 켜는 default-off 단계다.
    refine_v2_torso_enabled: bool = os.getenv("REFINE_V2_TORSO", "0") == "1"
    refine_v2_torso_max_delta_deg: float = float(os.getenv(
        "REFINE_V2_TORSO_MAX_DELTA_DEG", "8"))
    # 1.0부터 가장 큰 안전 alpha를 고른다. 문자열은 내림차순이어야 한다.
    refine_v2_blend_alphas: str = os.getenv(
        "REFINE_V2_BLEND_ALPHAS", "1.0,0.75,0.5,0.25")
    # 베이스 발 orientation/접촉 보존 게이트. COCO-17로 발 방향을 새로 만들지 않는다.
    refine_v2_foot_direction_deg: float = float(os.getenv(
        "REFINE_V2_FOOT_DIRECTION_DEG", "12"))
    refine_v2_ground_tolerance: float = float(os.getenv(
        "REFINE_V2_GROUND_TOLERANCE", "0.08"))
    # v2.5 제품 정책: 기본 aggressive도 final selector를 통과한 경우에만 반환한다.
    refine_default_mode: str = os.getenv(
        "REFINE_DEFAULT_MODE", "aggressive").strip().lower()
    refine_v25_selector_enabled: bool = os.getenv(
        "REFINE_V25_SELECTOR_ENABLED", "1") == "1"
    refine_v25_joint_nme_epsilon: float = float(os.getenv(
        "REFINE_V25_JOINT_NME_EPSILON", "0.000001"))
    refine_v25_endpoint_nme_epsilon: float = float(os.getenv(
        "REFINE_V25_ENDPOINT_NME_EPSILON", "0.000001"))
    refine_v25_pair_epsilon: float = float(os.getenv(
        "REFINE_V25_PAIR_EPSILON", "0.000001"))
    refine_v25_contact_epsilon: float = float(os.getenv(
        "REFINE_V25_CONTACT_EPSILON", "0.00000001"))
    # aggressive solver가 final selector의 mean joint L2와 같은 방향을 보도록
    # 추가하는 작은 surrogate. selector epsilon/안전 게이트는 바꾸지 않는다.
    refine_v25_joint_nme_weight: float = float(os.getenv(
        "REFINE_V25_JOINT_NME_WEIGHT", "0.15"))
    # full aggressive가 탈락했을 때 C→A 전역 alpha 후보를 독립 재검사한다.
    refine_v25_partial_alphas: str = os.getenv(
        "REFINE_V25_PARTIAL_ALPHAS", "0.75,0.5,0.25")
    # pair/contact 목적이 없고 아래 budget-risk 조건도 만족하면 A를 생략한다.
    refine_v25_skip_inactive_aggressive: bool = os.getenv(
        "REFINE_V25_SKIP_INACTIVE_AGGRESSIVE", "1") == "1"
    # C에서 관측 가능한 pair/contact가 남지 않았더라도 빠른 요청은 Joint NME
    # surrogate의 추가 이득을 위해 A를 시도한다. C가 전체 예산에서 이 비율 이상을
    # 쓴 고위험 요청만 A를 생략해 cooperative timeout 전에 C를 확정한다.
    refine_v25_inactive_skip_budget_fraction: float = float(os.getenv(
        "REFINE_V25_INACTIVE_SKIP_BUDGET_FRACTION", "0.25"))
    refine_v25_final_check_reserve_seconds: float = float(os.getenv(
        "REFINE_V25_FINAL_CHECK_RESERVE_SECONDS", "0.15"))
    refine_v25_aggressive_min_remaining_seconds: float = float(os.getenv(
        "REFINE_V25_AGGRESSIVE_MIN_REMAINING_SECONDS", "0.75"))
    # 요청별 cooperative timeout. solver residual 경계에서 중단하고 베이스로 복구한다.
    refine_timeout_seconds: float = float(os.getenv("REFINE_TIMEOUT_SECONDS", "5.0"))

    def __post_init__(self) -> None:
        if self.vlm_body_thinking_level not in {"", "minimal", "low", "medium", "high"}:
            raise ValueError("invalid VLM_BODY_THINKING_LEVEL")
        if self.body_classification_strategy not in {"legacy", "coarse", "integrated"}:
            raise ValueError("BODY_CLASSIFICATION_STRATEGY must be legacy, coarse or integrated")
        if self.pose_search_mode not in {"legacy", "perspective"}:
            raise ValueError("POSE_SEARCH_MODE must be legacy or perspective")
        if self.body_matching_mode not in {"off", "shadow", "auto"}:
            raise ValueError("BODY_MATCHING_MODE must be off, shadow or auto")
        if self.body_vlm_provider not in {"mock", "gemini", "openai"}:
            raise ValueError("BODY_VLM_PROVIDER must be mock, gemini or openai")
        if not math.isfinite(self.body_timeout_seconds) or self.body_timeout_seconds <= 0:
            raise ValueError("BODY_TIMEOUT_SECONDS must be positive and finite")
        if not 1 <= self.body_max_people <= 20:
            raise ValueError("BODY_MAX_PEOPLE must be in [1,20]")
        self.thumbnail_renderer = self.thumbnail_renderer.strip().lower()
        if self.thumbnail_renderer not in ("converter", "mannequin"):
            raise ValueError(
                "REFINE_THUMBNAIL_RENDERER must be 'converter' or 'mannequin'"
            )
        self.thumbnail_converter_url = self.thumbnail_converter_url.strip().rstrip("/")
        self.thumbnail_format = self.thumbnail_format.strip().lower()
        if self.thumbnail_format not in ("png", "jpeg"):
            raise ValueError("REFINE_THUMBNAIL_FORMAT must be 'png' or 'jpeg'")
        if self.thumbnail_timeout_seconds <= 0.0:
            raise ValueError("REFINE_THUMBNAIL_TIMEOUT_SECONDS must be positive")
        if not self.thumbnail_character_id.strip():
            raise ValueError("REFINE_THUMBNAIL_CHARACTER_ID must not be empty")
        if (not math.isfinite(self.hand_skin_screen_budget_seconds)
                or not 0 < self.hand_skin_screen_budget_seconds <= 60):
            raise ValueError("HAND_SKIN_SCREEN_BUDGET_SECONDS must be in (0,60]")
        from .hand_skin_capacity import validate_concurrency
        validate_concurrency(self.hand_skin_screen_concurrency)
        if bool(self.hand_skin_prevalidated_path) != bool(self.hand_skin_prevalidated_sha256):
            raise ValueError("hand prevalidation requires both path and SHA256")
        if self.hand_skin_prevalidated_sha256:
            import re
            if not re.fullmatch(r'[0-9a-f]{64}', self.hand_skin_prevalidated_sha256):
                raise ValueError("invalid hand prevalidation SHA256")
        self.pose_model_uri = self.pose_model_uri.strip()
        self.pose_models_root = self.pose_models_root.strip()
        self.pose_model_manifest = self.pose_model_manifest.strip()
        if not self.pose_models_root:
            raise ValueError("POSE_MODELS_ROOT must be non-empty")
        if (
            not math.isfinite(self.pose_model_download_budget_seconds)
            or self.pose_model_download_budget_seconds <= 0
        ):
            raise ValueError("POSE_MODEL_DOWNLOAD_BUDGET_SECONDS must be positive")
        if self.refine_default_mode not in ("conservative", "aggressive"):
            raise ValueError(
                "REFINE_DEFAULT_MODE must be 'conservative' or 'aggressive'"
            )
        if self.refine_v25_joint_nme_weight < 0.0:
            raise ValueError("REFINE_V25_JOINT_NME_WEIGHT must be non-negative")
        if not 0.0 <= self.refine_v253_up_leg_max_delta_deg <= 32.0:
            raise ValueError(
                "REFINE_V253_UP_LEG_MAX_DELTA_DEG must be in [0,32]"
            )
        if not (
            0.0 <= self.refine_v253_extension_delta_min_deg
            <= self.refine_v253_extension_delta_max_deg <= 90.0
        ):
            raise ValueError(
                "REFINE_V253 extension delta bounds must satisfy "
                "0 <= min <= max <= 90"
            )
        if not 0.0 <= self.refine_v253_straight_angle_min_deg <= 180.0:
            raise ValueError(
                "REFINE_V253_STRAIGHT_ANGLE_MIN_DEG must be in [0,180]"
            )
        if not 0.0 <= self.refine_v25_inactive_skip_budget_fraction <= 1.0:
            raise ValueError(
                "REFINE_V25_INACTIVE_SKIP_BUDGET_FRACTION must be in [0,1]"
            )


CFG = Config()
