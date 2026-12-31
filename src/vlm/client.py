"""
VLM 클라이언트 추상화.

한 provider에 묶이지 않도록 인터페이스로 감싼다(설계 원칙: 기성 모델, 교체 가능).
- MockVLMClient  : 오프라인 기본. 규칙 기반으로 그럴듯한 결과 반환 → API 키 없이 파이프라인 전체 실행.
- GeminiVLMClient : gemini-2.5-flash. 저비용·그라운딩·구조화 출력에 강함(2주 스프린트 권장 기본값).
- OpenAIVLMClient : gpt-5-mini. 구조화 출력이 매우 안정적인 대안.

실제 어댑터는 import를 지연시켜 의존성 없이도 mock이 돌아가게 한다.
"""
from __future__ import annotations

from src.ai_meter import generate as generate_metered
import json
import math
import os
import random
import re
import time
from typing import Optional

from ..schema import VLMAnalysis, BBox, Shot, Action, View, Relationship
from ..config import CFG
from ..body_scope import BodyScope, parse_person_scopes
from ..person_tags import parse_person_values, stated_value
from ..logging_setup import log_info, log_warn
from ..pose_query import validated_object_hands
from . import prompts
from .failures import classify_failure, failure_reason, NONRETRYABLE_REASONS
from ..refine_evidence import enabled as refine_evidence_enabled, parse_refine_evidence, response_trace


_MAX_VLM_PEOPLE = 20


def _coerce(analysis: dict, img_w: int, img_h: int) -> VLMAnalysis:
    """VLM이 준 dict(JSON)를 타입 안전한 VLMAnalysis로 변환. 잘못된 값은 안전 폴백."""
    def pick(enum_cls, val, default):
        try:
            return enum_cls(val)
        except Exception:
            return default

    raw_boxes = analysis.get("approx_boxes", []) or []
    if not isinstance(raw_boxes, list):
        raw_boxes = []
    try:
        num = int(analysis.get("num_people", len(raw_boxes)) or 0)
    except (TypeError, ValueError, OverflowError):
        num = len(raw_boxes)
    num = max(0, min(num, _MAX_VLM_PEOPLE))

    boxes = []
    # Keep a placeholder for a malformed box: per-person visibility arrays use
    # the same model-provided order and must not shift to a different person.
    for b in raw_boxes[:_MAX_VLM_PEOPLE]:
        try:
            # 0~1 정규화 좌표를 픽셀로 환산(대략)
            coordinates = [float(b[key]) for key in ("x1", "y1", "x2", "y2")]
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError("non-finite VLM box")
            boxes.append(BBox(
                x1=coordinates[0] * img_w, y1=coordinates[1] * img_h,
                x2=coordinates[2] * img_w, y2=coordinates[3] * img_h,
                source="vlm", score=0.5,
            ))
        except (KeyError, TypeError, ValueError, OverflowError):
            boxes.append(None)

    lower_body_visible, lower_body_visibility_known = parse_lower_body(
        analysis.get("lower_body_visible"), num)
    person_bodies = []
    if "person_bodies" in analysis:
        from ..experimental.body_matching.integrated import parse_bodies
        person_bodies = parse_bodies(analysis["person_bodies"], num)
    evidence = None
    if refine_evidence_enabled():
        evidence = parse_refine_evidence(
            analysis.get("refine_observations"), expected_person_ids=range(num),
            body_scopes={i: scope for i, scope in enumerate(
                parse_person_scopes(analysis.get("body_scopes"), num)) if scope is not None},
        ).to_serializable()
    return VLMAnalysis(
        num_people=num,
        shot=pick(Shot, analysis.get("shot"), Shot.FULL_HALF),
        action=pick(Action, analysis.get("action"), Action.OTHER),
        view=pick(View, analysis.get("view"), View.FRONT),
        relationship=pick(Relationship, analysis.get("relationship"),
                          Relationship.SOLO if num <= 1 else Relationship.TALKING),
        approx_boxes=boxes,
        dialogue=analysis.get("dialogue"),
        raw=analysis,
        person_bodies=person_bodies,
        refine_evidence=evidence,
        lower_body_visible=lower_body_visible,
        lower_body_visibility_known=lower_body_visibility_known,
        body_scopes=parse_person_scopes(analysis.get("body_scopes"), num),
        person_actions=parse_person_values(analysis.get("person_actions"), num, Action),
        person_views=parse_person_values(analysis.get("person_views"), num, View),
        stated_tags={
            "shot": stated_value(analysis.get("shot"), Shot),
            "action": stated_value(analysis.get("action"), Action),
            "view": stated_value(analysis.get("view"), View),
            "relationship": stated_value(analysis.get("relationship"), Relationship),
        },
    )


def parse_lower_body(raw: object, count: int) -> tuple[list[bool], list[bool]]:
    """approx_boxes 순서의 하체 가시성과, 그 값이 실제 provider 응답에서 왔는지."""
    if isinstance(raw, list) and len(raw) == count:
        return [value is True for value in raw], [isinstance(value, bool) for value in raw]
    # refine은 fail-closed로 동결하되, 검색은 누락을 '반신'으로 해석하지 않는다.
    return [False] * max(count, 0), [False] * max(count, 0)


def _extract_json(text: str) -> dict:
    """모델 출력에서 첫 JSON 블록만 안전하게 파싱."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"VLM 응답에서 JSON을 찾지 못함: {text[:200]}")
    return json.loads(m.group(0))


class VLMUnavailable(RuntimeError):
    """상류 VLM이 요청을 처리하지 못했다(요청 제한·일일 한도·5xx·데드라인).

    파이프라인 버그와 구분하기 위한 타입이다. 이 구분이 없으면 Gemini 과부하가
    `/analyze`에서 처리되지 않은 예외로 올라가 500 + P2 UNHANDLED_ERROR 알림이 되고,
    사용자는 "다른 이미지로 다시 시도해 주세요"라는 잘못된 안내를 받는다. 다른 이미지를
    넣어도 상류가 붐비는 동안에는 똑같이 실패한다.

    호출자(api/app.py)가 503과 원인별 재시도 안내로 번역한다.
    """

    def __init__(self, message: str, *, status: int | None = None,
                 attempts: int = 0, elapsed_seconds: float = 0.0,
                 reason: str | None = None, retry_after_seconds: float | None = None):
        super().__init__(message)
        self.status = status
        self.attempts = attempts
        self.elapsed_seconds = elapsed_seconds
        self.reason = reason or failure_reason(status, timed_out=status is None)
        self.retryable = self.reason not in NONRETRYABLE_REASONS
        self.retry_after_seconds = retry_after_seconds


class BaseVLMClient:
    def analyze(self, image, img_w: int, img_h: int) -> VLMAnalysis:  # noqa
        raise NotImplementedError

    def tag_people(self, image, boxes: list) -> Optional[dict]:
        """인물별 태그만 받는 두 번째 호출. 지원하지 않거나 실패하면 None.

        분석 호출과 분리돼 있어 이 호출이 어떻게 되든 route·인원수·박스는 바뀌지 않는다.
        """
        return None

    def describe_people(self, image, boxes: list):
        """관절 근거가 부족한 인물의 자세 설명(04J-286). ``DescribeOutcome``을 돌려준다.

        지원하지 않는 provider는 '의미 근거 없음'이 아니라 오류로 답한다 — 판단 불가와
        섞이면 provider 미지원이 러프 품질 문제로 집계되기 때문이다.
        """
        from ..search_routing import DescribeOutcome

        return DescribeOutcome("error", error_reason="describe_not_supported",
                               retryable=False, provider=type(self).__name__)

    def read_hands(self, image, boxes: list) -> Optional[dict]:
        """인물별 손 모양(04J-290). 지원하지 않는 provider는 None → 손은 기본값."""
        return None

    def rerank(self, image, candidates: list, query_tags: dict) -> list:
        """
        Top-N 후보를 의미 기준으로 재정렬(선택). 기본은 no-op(순서 유지).
        실제 구현은 후보 썸네일 + 쿼리 컷을 함께 넣어 순위를 반환하게 만든다.
        """
        return list(range(len(candidates)))


class MockVLMClient(BaseVLMClient):
    """
    이미지 파일명/메타의 힌트를 규칙으로 읽어 결과를 만든다.
    파이프라인·검색·스키마를 API 없이 end-to-end로 검증하기 위한 스텁.
    실제 그림 이해는 하지 않는다(그건 Gemini/OpenAI 어댑터의 몫).
    """
    def analyze(self, image, img_w: int, img_h: int) -> VLMAnalysis:
        hint = str(getattr(image, "hint", "") or image if isinstance(image, str) else "")
        hint = hint.lower()

        shot = Shot.FULL_HALF
        if "bust" in hint or "흉상" in hint:
            shot = Shot.BUST
        elif "face" in hint or "head" in hint or "얼굴" in hint or "두상" in hint:
            shot = Shot.FACE

        action = Action.STANDING
        for a in Action:
            if a.value in hint:
                action = a
        view = View.FRONT
        for v in View:
            if v.value in hint:
                view = v

        num = 2 if ("2p" in hint or "two" in hint or "2인" in hint) else 1
        rel = Relationship.SOLO
        if num >= 2:
            rel = Relationship.HUGGING if "hug" in hint else Relationship.TALKING

        boxes = []
        if num == 1:
            boxes = [BBox(0.3*img_w, 0.1*img_h, 0.7*img_w, 0.95*img_h, "vlm", 0.5)]
        else:
            boxes = [
                BBox(0.05*img_w, 0.1*img_h, 0.5*img_w, 0.95*img_h, "vlm", 0.5),
                BBox(0.5*img_w, 0.1*img_h, 0.95*img_w, 0.95*img_h, "vlm", 0.5),
            ]
        lower_hidden = any(token in hint for token in (
            "half_body", "half-body", "lower_hidden", "반신", "하체 비관측",
        ))
        # 인물별 태그를 묻는 프롬프트일 때만 실제 provider처럼 인물별 배열을 돌려준다.
        person_tags = CFG.vlm_prompt_version in prompts.PERSON_TAG_VERSIONS
        raw = {
            "mock": True,
            "hint": hint,
            "lower_body_visible": [not lower_hidden] * num,
        }
        if person_tags:
            raw["person_actions"] = [action.value] * num
            raw["person_views"] = [view.value] * num
        return VLMAnalysis(
            num, shot, action, view, rel, boxes,
            dialogue=None,
            raw=raw,
            lower_body_visible=[not lower_hidden] * num,
            lower_body_visibility_known=[True] * num,
            body_scopes=[
                BodyScope.HEAD if shot == Shot.FACE else
                BodyScope.BUST if shot == Shot.BUST else
                BodyScope.HALF if lower_hidden else BodyScope.FULL
            ] * num,
            person_actions=[action] * num if person_tags else [],
            person_views=[view] * num if person_tags else [],
            stated_tags={"shot": shot.value, "action": action.value,
                         "view": view.value, "relationship": rel.value},
        )


def _mock_describe(self, image, boxes: list):
    """hint 문자열로 설명을 흉내 낸다. 'describe_fail'이면 VLM 오류, 'vague'면 일반 설명."""
    from ..search_routing import DescribeOutcome, PoseDescription

    hint = str(getattr(image, "hint", "") or image if isinstance(image, str) else "").lower()
    if "describe_fail" in hint:
        return DescribeOutcome("error", error_reason="rate_limited", retryable=True,
                               retry_after_seconds=30.0, provider="mock")
    descriptions = {}
    for index, _box in enumerate(boxes):
        if "unreadable" in hint:
            descriptions[index] = PoseDescription(visible=False, certainty="low")
        elif "vague" in hint:
            descriptions[index] = PoseDescription(
                postures=["standing"], body_details="", search_text="서 있는 사람",
                certainty="low")
        else:
            descriptions[index] = PoseDescription(
                postures=["standing"], actions=["run"], domains=["sports"],
                activities=["athletics"], intents=["prepare_action"],
                body_details="팔과 다리를 앞뒤로 크게 엇갈려 뻗음",
                search_text="큰 보폭으로 팔다리를 엇갈려 달리는 자세", certainty="medium")
    return DescribeOutcome("ok", descriptions=descriptions, provider="mock")


MockVLMClient.describe_people = _mock_describe


def parse_pose_descriptions(payload, count: int, *, vocabulary=None) -> dict:
    """설명 응답 → {인덱스: PoseDescription}. 길이가 다르면 통째로 버린다(한 칸 밀림 방지)."""
    from ..search_routing import PoseDescription
    from ..semantic_vocab import VOCABULARY
    from ..body_language import validated_observations
    from ..pose_relations import validate_relations
    from .description_contract import DescriptionResponseError

    vocabulary = VOCABULARY if vocabulary is None else vocabulary

    people = payload.get("people") if isinstance(payload, dict) else None
    if not isinstance(people, list) or len(people) != count:
        raise DescriptionResponseError("people_count_mismatch", "people")
    groups = {
        "postures": "posture", "actions": "action", "domains": "domain",
        "activities": "activity", "objects": "object", "intents": "intent",
        "emotions": "emotion",
    }
    out = {}
    for index, item in enumerate(people):
        if not isinstance(item, dict):
            raise DescriptionResponseError("invalid_person", "people.item")
        kept, dropped = {}, {}
        for field_name, group in groups.items():
            values = item.get(field_name)
            values = values if isinstance(values, list) else []
            allowed = vocabulary[group]
            kept[field_name] = list(dict.fromkeys(
                value for value in values if isinstance(value, str) and value in allowed))
            bad = [value for value in values if not (isinstance(value, str) and value in allowed)]
            if bad:
                dropped[field_name] = [str(value)[:40] for value in bad][:10]
        certainty = item.get("certainty")
        observations = validated_observations(item.get("body_observations"))
        raw_observations = item.get("body_observations")
        if isinstance(raw_observations, dict):
            invalid = {str(k)[:40]: str(v)[:40] for k, v in raw_observations.items()
                       if k not in observations}
            if invalid:
                dropped["body_observations"] = invalid
        context = item.get("context_evidence")
        context = context.strip()[:200] if isinstance(context, str) else ""
        if not context:
            # Interpretations without evidence cannot dominate the main query.
            for name in ("domains", "activities", "objects", "intents", "emotions"):
                if kept[name]:
                    dropped[f"ungrounded_{name}"] = kept[name]
                    kept[name] = []
        from ..pose_requirements import clean_arm_states,hand_counts
        counts=hand_counts(item.get('held_object_hand_counts'))
        for obj,side in validated_object_hands(item.get('held_object_hands'),kept['objects']).items():
            if side in ('left','right','both'):counts.setdefault(obj,'two' if side=='both' else 'one')
        out[index] = PoseDescription(
            visible=item.get("visible") is not False,
            body_details=str(item.get("body_details") or "")[:300],
            search_text=str(item.get("search_text") or "")[:200],
            certainty=certainty if certainty in ("high", "medium", "low") else None,
            body_observations=observations, context_evidence=context,
            held_object_hands=validated_object_hands(
                item.get('held_object_hands'),kept['objects']),
            held_object_hand_counts={k:v for k,v in counts.items() if k in kept['objects']},
            arm_states=clean_arm_states(item.get('arm_states')),
            pose_relations=validate_relations(item.get('pose_relations')),
            visible_scope=item.get('visible_scope') if item.get('visible_scope') in ('full','half','bust','shoulder_head','head') else None,
            head_view=item.get('head_view') if item.get('head_view') in ('front','profile_left','profile_right','back','three_quarter_left','three_quarter_right') else None,
            dropped=dropped, **kept,
        )
    return out


def describe_failure_reason(error: Exception) -> tuple[str, bool, Optional[float]]:
    """설명 호출 실패 → (reason, retryable, retry_after). 04J-294 분류가 있으면 그대로 쓴다."""
    status = _http_status(error)
    timed_out = _is_timeout(error)
    upstream = timed_out or status in {401, 402, 403, 429} or (status is not None and 500 <= status < 600)
    if not upstream:
        # 우리 쪽(파싱·스키마·SDK) 문제. 상류 혼잡으로 분류하지 않는다.
        return ("invalid_response" if isinstance(error, (ValueError, KeyError))
                else "provider_error"), False, None
    try:
        from .failures import classify_failure  # 04J-294(PR #86) 병합 후 존재
    except ImportError:
        classify_failure = None
    if classify_failure is not None:
        reason, delay = classify_failure(error, status, timed_out=timed_out)
    else:
        reason = ("timeout" if timed_out else "rate_limited" if status == 429
                  else "upstream_unavailable" if status == 503 else "upstream_error")
        delay = None
    return reason, reason not in NONRETRYABLE_REASONS, delay


class GeminiVLMClient(BaseVLMClient):
    """Gemini Flash 어댑터 (현행 google-genai SDK). `pip install google-genai pillow`, env GEMINI_API_KEY.
    모델은 GEMINI_MODEL env로 지정(기본 gemini-2.5-flash). 최신 Flash로 올리려면 그 값을 바꾼다."""
    provider = "gemini"

    def __init__(self, model: Optional[str] = None, *, client=None, sleep=time.sleep,
                 jitter=random.uniform, clock=time.monotonic):
        if client is None:
            from google import genai            # 신 SDK: from google import genai
            from google.genai import types
            import os
            client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"],
                http_options=types.HttpOptions(timeout=getattr(CFG, self.provider + "_request_timeout_ms")),
            )
        self._client = client
        self._model = model or CFG.gemini_model
        self._sleep = sleep
        self._jitter = jitter
        # 예산 계산의 시계. 테스트가 느린 503을 시뮬레이션하려면 주입할 수 있어야 한다.
        self._clock = clock

    @staticmethod
    def _to_part(image):
        """PIL.Image 또는 파일경로 → genai Part(png bytes)."""
        from google.genai import types
        from PIL import Image
        import io
        img = Image.open(image) if isinstance(image, str) else image
        buf = io.BytesIO(); img.convert("RGB").save(buf, format="PNG")
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

    def tag_people(self, image, boxes: list) -> Optional[dict]:
        """태그 전용 호출. 재시도하지 않는다 — 기록용 값이라 사용자를 기다리게 하지 않는다."""
        from google.genai import types

        started = self._clock()
        try:
            resp = generate_metered(self._client,
                model=self._model,
                contents=[prompts.person_tags_prompt(boxes), self._to_part(image)],
                config=types.GenerateContentConfig(
                    system_instruction=prompts.PERSON_TAGS_SYSTEM,
                    response_mime_type="application/json",
                    temperature=0,
                    http_options=types.HttpOptions(
                        timeout=CFG.vlm_person_tags_timeout_ms),
                ),
            )
            payload = _extract_json(resp.text)
            log_info(f"{self.provider}_person_tags", model=self._model, status="ok",
                     people=len(boxes),
                     elapsedMs=round((self._clock() - started) * 1000))
            return payload if isinstance(payload, dict) else None
        except Exception as error:
            # 실패를 올려 보내지 않는다. 분석은 이미 끝났고 태그는 없어도 되는 값이다.
            log_warn(f"{self.provider}_person_tags", model=self._model, status="failed",
                     errorType=type(error).__name__,
                     elapsedMs=round((self._clock() - started) * 1000))
            return None

    def read_hands(self, image, boxes: list) -> Optional[dict]:
        """손 모양 전용 호출. 실패하면 기존 기본 손으로 반환한다."""
        from google.genai import types
        from converter.hand_library import load_library

        library = load_library()
        presets = [(p.preset_id, p.label_ko, p.vlm_hint, library.categories[p.category])
                   for p in library.presets.values()]
        hand_prompt = prompts.hand_shapes_prompt(boxes, presets)
        evidence_options = {}
        if refine_evidence_enabled():
            hand_prompt = prompts.refine_evidence_prompt(hand_prompt, kind="contacts")
            from ..refine_evidence import hand_response_schema
            evidence_options["response_json_schema"] = hand_response_schema()
        started = self._clock()
        try:
            resp = generate_metered(self._client,
                model=self._model,
                contents=[hand_prompt, self._to_part(image)],
                config=types.GenerateContentConfig(
                    system_instruction=prompts.HAND_SHAPES_SYSTEM,
                    response_mime_type="application/json",
                    temperature=0,
                    http_options=(_gemini_attempt_options(types, CFG.vlm_hand_shapes_timeout_ms)
                                  if refine_evidence_enabled() else types.HttpOptions(timeout=CFG.vlm_hand_shapes_timeout_ms)),
                    **evidence_options,
                ),
            )
            payload = _extract_json(resp.text)
            if refine_evidence_enabled() and isinstance(payload, dict):
                payload["refine_evidence"] = parse_refine_evidence(
                    payload.get("refine_contacts"), expected_person_ids=range(len(boxes)), kind="contacts",
                    provenance=response_trace(resp, provider=self.provider, model=self._model, logical_call_id="read_hands"),
                ).to_serializable()
            log_info(f"{self.provider}_hand_shapes", model=self._model, status="ok",
                     people=len(boxes),
                     elapsedMs=round((self._clock() - started) * 1000))
            return payload if isinstance(payload, dict) else None
        except Exception as error:
            log_warn(f"{self.provider}_hand_shapes", model=self._model, status="failed",
                     errorType=type(error).__name__,
                     elapsedMs=round((self._clock() - started) * 1000))
            return None

    def describe_people(self, image, boxes: list):
        from ..analysis_budget import bounded_deadline
        deadline = bounded_deadline(self._clock() + max(1, CFG.routing_describe_budget_ms) / 1000,
            reserve=max(0, CFG.routing_describe_reserve_ms) / 1000)
        if len(boxes) > 1 and CFG.routing_describe_person_crops:
            from .person_crops import describe_cropped_people
            return describe_cropped_people(self, image, boxes, deadline)
        return self._describe_people_bounded(image, boxes, deadline=deadline)

    def _describe_people_bounded(self, image, boxes, *, deadline, stop=None):
        """At most two attempts; retry gets more time, never unbounded waiting.

        Description, backoff and independent review share at most 45 seconds,
        shortened by the request deadline with 15 seconds reserved for matching.
        Prompt/schema/model and quality/abstention rules remain unchanged.
        """
        started = self._clock()
        from ..analysis_budget import bounded_deadline
        from ..hand_skin_parallel import request_cancelled
        deadline = bounded_deadline(deadline,
            reserve=max(0, CFG.routing_describe_reserve_ms) / 1000)
        cancelled = stop or request_cancelled.get()
        first_timeout = max(1, CFG.routing_describe_timeout_ms)
        attempts = 0
        result = None
        for attempt in (1, 2):
            if cancelled is not None and cancelled.is_set():
                break
            if attempt == 2:
                if result.status != 'error' or not result.retryable:
                    break
                hint = result.retry_after_seconds or 0
                # Do not shorten a long provider cooldown to force a retry.
                if hint > 2:
                    break
                delay = max(hint, self._jitter(.5, 1.))
                if self._clock() + delay + 1. >= deadline:
                    break
                self._sleep(delay)
            if cancelled is not None and cancelled.is_set():
                break
            remaining_ms = int((deadline - self._clock()) * 1000)
            if remaining_ms < 1:
                break
            timeout_ms = min(first_timeout * attempt, remaining_ms)
            log_info(f'{self.provider}_pose_describe_attempt', model=self._model,
                     attempt=attempt, timeoutMs=timeout_ms,
                     remainingBudgetMs=remaining_ms)
            result = self._describe_people_once(image, boxes, timeout_ms)
            attempts += 1
        if result is None:
            from ..search_routing import DescribeOutcome
            result = DescribeOutcome('error', error_reason='timeout',
                                     retryable=True, provider=self.provider)
        result.attempts = attempts
        result.elapsed_ms = (self._clock() - started) * 1000
        log_info(f'{self.provider}_pose_describe_summary', model=self._model,
                 status=result.status, attempts=attempts,
                 failureReason=result.error_reason,
                 elapsedMs=round(result.elapsed_ms))
        if result.status == 'ok' and any(d and (d.held_object_hands or d.pose_relations) for d in result.descriptions.values()):
            remaining_ms = max(0, int((deadline - self._clock()) * 1000))
            if cancelled is not None and cancelled.is_set():
                remaining_ms = 0
            self._review_pose_sides(image, boxes, result.descriptions, min(20000, remaining_ms))
        result.elapsed_ms = (self._clock() - started) * 1000
        return result

    def _review_pose_sides(self, image, boxes, descriptions, timeout_ms=20000):
        from google.genai import types
        from ..pose_relations import validate_relations
        requested=[{'objects':list(d.held_object_hands), 'actions':[r['kind'] for r in d.pose_relations]} if d else {} for d in descriptions.values()]
        prompt=('러프의 각 인물 팔 연결만 독립 검수한다. 인물 기준 좌우다. 화면 위치만으로 판정 금지. '
            '손목-팔꿈치-어깨 연결이 가려지거나 모호하면 unknown. 물건을 쥔 손과 만진 손을 구분. '
            '박스 순서대로 people 배열. 각 항목은 held_object_hands(물건: left/right/both/unknown), '
            'chain_visible(boolean), evidence(팔 연결 근거), pose_relations 배열(kind,side,chain_visible,side_confidence:high/unknown,evidence). '
            '확인할 물건/동작만 답하고 새 사람/좌표는 만들지 않는다. JSON만 반환. '
            +json.dumps({'boxes':boxes,'requested':requested},ensure_ascii=False))
        try:
            if timeout_ms < 1:
                raise TimeoutError("side_review_budget_exhausted")
            resp=generate_metered(self._client, model=self._model,contents=[prompt,self._to_part(image)],
                config=types.GenerateContentConfig(response_mime_type='application/json',temperature=0,
                    http_options=_gemini_attempt_options(types, timeout_ms)))
            rows=_extract_json(resp.text)['people']
            if not isinstance(rows,list) or len(rows)!=len(boxes):raise ValueError('side_review_length')
        except Exception:
            rows=[{} for _ in boxes]
        for i,d in descriptions.items():
            if not d:continue
            row=rows[i] if isinstance(rows[i],dict) else {}
            second=validated_object_hands(row.get('held_object_hands'),d.objects)
            changes=[]
            for obj,side in d.held_object_hands.items():
                if row.get('chain_visible') is not True or not row.get('evidence') or second.get(obj)!=side:
                    changes.append({'object':obj,'initial':side,'review':second.get(obj),'status':'abstain'})
                    d.held_object_hands[obj]='unknown'
            reviewed=validate_relations(row.get('pose_relations'))
            for relation in d.pose_relations:
                other=next((r for r in reviewed if r['kind']==relation['kind']),{})
                if relation['side']!='unknown' and other.get('side')!=relation['side']:
                    changes.append({'action':relation['kind'],'initial':relation['side'],'review':other.get('side'),'status':'abstain'})
                    relation['side']='unknown';relation['side_confidence']='unknown'
            d.laterality_review=dict(status='reviewed' if row else 'unavailable_abstain',changes=changes,
                evidence=str(row.get('evidence') or '')[:300],independent=True,not_ground_truth=True)

    def _describe_people_once(self, image, boxes: list, timeout_ms=None):
        """Single request; caller controls the bounded retry."""
        from google.genai import types
        from ..search_routing import DescribeOutcome
        from .description_contract import description_schema, description_payload, DescriptionResponseError

        started = self._clock()
        from .person_crops import active_person_crop
        prompt = prompts.pose_describe_prompt(boxes)
        if active_person_crop.get():
            prompt = ("원본에서 한 인물 주변만 자른 이미지다. 아래 박스로 지정한 대상 한 명만 설명하라. "
                "주변 인물이나 화면·그림 속의 다른 인물 자세를 대상에게 섞지 마라. "
                "잘린 몸을 복원하지 말고 실제 보이는 부위와 방향만 설명하라.\n" + prompt)
        try:
            resp = generate_metered(self._client,
                model=self._model,
                contents=[prompt, self._to_part(image)],
                config=types.GenerateContentConfig(
                    system_instruction=prompts.POSE_DESCRIBE_SYSTEM,
                    response_json_schema=description_schema(len(boxes)),
                    response_mime_type="application/json",
                    temperature=0,
                    http_options=_gemini_attempt_options(types, timeout_ms if timeout_ms is not None else CFG.routing_describe_timeout_ms),
                ),
            )
            descriptions = parse_pose_descriptions(description_payload(resp.text), len(boxes))
        except Exception as error:  # noqa: BLE001 - 상태로 돌려준다
            reason, retryable, delay = describe_failure_reason(error)
            elapsed = (self._clock() - started) * 1000
            log_warn(f"{self.provider}_pose_describe", model=self._model, status="failed",
                     failureReason=reason, errorType=type(error).__name__,
                     validationCode=error.code if isinstance(error, DescriptionResponseError) else None,
                     validationField=error.field if isinstance(error, DescriptionResponseError) else None,
                     upstreamStatus=_http_status(error), elapsedMs=round(elapsed))
            return DescribeOutcome("error", error_reason=reason, retryable=retryable,
                                   retry_after_seconds=delay, elapsed_ms=elapsed,
                                   provider=self.provider)
        elapsed = (self._clock() - started) * 1000
        log_info(f"{self.provider}_pose_describe", model=self._model, status="ok",
                 people=len(boxes), promptVersion=prompts.POSE_DESCRIBE_VERSION,
                 elapsedMs=round(elapsed))
        return DescribeOutcome("ok", descriptions=descriptions, elapsed_ms=elapsed,
                               provider=self.provider)

    def analyze_for_pipeline(self, image, img_w: int, img_h: int) -> VLMAnalysis:
        return self.analyze(image, img_w, img_h, _defer_body_review=True)

    def analyze(self, image, img_w: int, img_h: int, *, _defer_body_review=False) -> VLMAnalysis:
        from google.genai import types
        part = self._to_part(image)
        from ..experimental.body_matching.integrated import enabled, analysis_prompt
        prompt = prompts.user_template(CFG.vlm_prompt_version)
        body_enabled = enabled(CFG)
        system = prompts.SYSTEM
        if body_enabled:
            prompt = analysis_prompt(prompt)
            from ..experimental.body_matching.integrated import SYSTEM_EXTENSION
            system += SYSTEM_EXTENSION
        body_options = {}
        if body_enabled and CFG.vlm_prompt_version == "p3-output-scope":
            from ..experimental.body_matching.integrated import response_schema
            body_options["response_json_schema"] = response_schema()
        if refine_evidence_enabled():
            from ..refine_evidence import extend_analysis_schema
            from ..experimental.body_matching.integrated import response_schema
            prompt = prompts.refine_evidence_prompt(prompt)
            schema = body_options.get("response_json_schema") or response_schema()
            if not body_enabled:
                schema["properties"].pop("person_bodies", None)
                schema["required"] = [key for key in schema["required"] if key != "person_bodies"]
            body_options["response_json_schema"] = extend_analysis_schema(schema)
        if body_enabled and CFG.vlm_body_thinking_level:
            body_options["thinking_config"] = types.ThinkingConfig(thinking_level=CFG.vlm_body_thinking_level)
        attempts = max(1, getattr(CFG, self.provider + "_max_attempts"))
        # 재시도가 BFF의 분석 상한(기본 120초)을 먹어 치우지 않게 VLM 단계 전체에 예산을 둔다.
        # 예산이 없으면 timeout을 올릴 때마다 최악 지연이 attempts배로 늘어난다.
        full_timeout = getattr(CFG, self.provider + "_request_timeout_ms") / 1000
        min_attempt = max(1.0, getattr(CFG, self.provider + "_min_attempt_seconds"))
        started_all = self._clock()
        deadline = started_all + getattr(CFG, self.provider + "_total_budget_seconds")
        for attempt in range(1, attempts + 1):
            # ⚠ 이번 시도의 상한은 **남은 예산**이다. 전체 timeout을 그대로 쓰면 예산을
            #   넘겨 BFF가 먼저 끊는다. 반대로 "남은 예산이 전체 timeout보다 작으면
            #   아예 시도하지 않는" 규칙이면 재시도가 사실상 사라진다 — 실제로 503은
            #   4~35초씩 걸려 돌아와서, 예산 75초에 45초 timeout이면 두 번째 시도조차
            #   못 했다(2026-08-21 프로덕션: 실패 4건 중 2건이 budget_exhausted).
            remaining = deadline - self._clock()
            # 0 이하로 내려가지만 않으면 된다. 하한을 min_attempt로 두면 운영자가
            # 설정한 timeout보다 **긴** 시도가 나가 버린다.
            timeout_seconds = max(0.05, min(full_timeout, remaining))
            started = self._clock()
            try:
                resp = generate_metered(self._client,
                    model=self._model,
                    contents=[prompt, part],
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        response_mime_type="application/json",
                        temperature=0,
                        # 요청 단위 상한. 클라이언트 생성 시의 값(전체 timeout)을 덮어쓴다.
                        http_options=_gemini_attempt_options(types, int(timeout_seconds * 1000)),
                        **body_options,
                    ),
                )
                log_info(
                    f"{self.provider}_request",
                    model=self._model,
                    attempt=attempt,
                    status="ok",
                    elapsedMs=round((self._clock() - started) * 1000),
                )
                analysis = _coerce(_extract_json(resp.text), img_w, img_h)
                if analysis.refine_evidence is not None:
                    analysis.refine_evidence["call_trace"] = response_trace(
                        resp, provider=self.provider, model=self._model, logical_call_id="analyze", attempts=attempt)
                if body_enabled and getattr(CFG, "body_integrated_review_enabled", True):
                    # Optional read-only body review must never retry/replace a
                    # successful control analysis or receive a fresh time budget.
                    try:
                        from ..experimental.body_matching.integrated_review import review_uncertain, start_pipeline_review
                        if _defer_body_review:
                            start_pipeline_review(self, image, analysis, CFG, deadline)
                        else:
                            # Standalone callers retain their synchronous contract.
                            review_uncertain(self, image, analysis, CFG, deadline)
                    except Exception as review_error:
                        log_warn("integrated_body_review", status="failed",
                                 errorType=type(review_error).__name__)
                return analysis
            except Exception as error:
                status = _http_status(error)
                timed_out = _is_timeout(error)
                failure, retry_after = classify_failure(error, status, timed_out=timed_out)
                upstream = status in {401, 402, 403, 429} or (status is not None and 500 <= status < 600) or timed_out
                transient = upstream and not timed_out and failure not in NONRETRYABLE_REASONS
                left = deadline - self._clock()
                base_delay = min(getattr(CFG, self.provider + "_retry_base_seconds") * (2 ** (attempt - 1)),
                                 getattr(CFG, self.provider + "_retry_max_seconds"))
                delay = max(0.0, self._jitter(base_delay * 0.8, base_delay * 1.2),
                            retry_after or 0.0)
                # 남은 예산으로 의미 있는 시도를 한 번 더 할 수 있을 때만 재시도한다.
                budget_left = left >= delay + min_attempt
                # timeout은 재시도하지 않는다 — 끊긴 호출도 Gemini 쪽에서는 계속 생성
                # 중일 수 있어 재시도가 비용만 두 배로 쓴다. 대신 데드라인을 넉넉히 잡는다.
                retryable = transient and attempt < attempts and budget_left
                reason = (
                    "retrying" if retryable
                    else "timed_out" if timed_out
                    else "daily_quota_exhausted" if failure == "daily_quota_exhausted"
                    else "not_transient" if not transient
                    else "attempts_exhausted" if attempt >= attempts
                    else "budget_exhausted"
                )
                log_warn(
                    f"{self.provider}_request",
                    model=self._model,
                    attempt=attempt,
                    status=status or "error",
                    retry=retryable,
                    retryDecision=reason,
                    failureReason=failure if upstream else None,
                    retryAfterSeconds=retry_after,
                    timeoutSeconds=round(timeout_seconds, 1),
                    budgetLeftSeconds=round(max(0.0, left), 1),
                    elapsedMs=round((self._clock() - started) * 1000),
                    errorCode=f"{self.provider.upper()}_{status}" if status else f"{self.provider.upper()}_ERROR",
                )
                if not retryable:
                    if upstream:
                        # 상류 혼잡을 파이프라인 버그와 같은 통로로 올리지 않는다.
                        raise VLMUnavailable(
                            f"VLM 상류가 응답하지 못했다({reason})",
                            status=status,
                            attempts=attempt,
                            elapsed_seconds=self._clock() - started_all,
                            reason=failure,
                            retry_after_seconds=retry_after,
                        ) from error
                    raise
                if delay:
                    self._sleep(delay)
        raise RuntimeError("unreachable")


def _gemini_attempt_options(types, timeout_ms):
    # SDK 1.10 has no retry layer/options; newer SDKs must not nest retries
    # under our quota classification and total request budget.
    options = {"timeout": timeout_ms}
    if "retry_options" in types.HttpOptions.model_fields:
        options["retry_options"] = types.HttpRetryOptions(attempts=1)
    return types.HttpOptions(**options)


def _http_status(error: Exception) -> int | None:
    """google-genai APIError와 테스트 대역에서 HTTP 상태 코드를 안전하게 읽는다."""
    for name in ("code", "status_code"):
        value = getattr(error, name, None)
        if isinstance(value, int):
            return value
    return None


# httpx의 timeout 계열. 이름으로 보는 이유는 아래 주석 참고.
_TIMEOUT_CLASS_NAMES = frozenset({
    "TimeoutError", "TimeoutException",
    "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "APITimeoutError",
})


def _is_timeout(error: Exception) -> bool:
    """요청 데드라인에 잘린 실패인가.

    이 모듈은 google-genai·httpx 없이도 import돼야 하므로(mock 우선 저장소, 코어 의존성은
    numpy뿐) isinstance 대신 클래스 이름으로 본다. 상태 코드가 없다는 것만으로 timeout이라고
    보면 안 된다 — JSON 파싱 실패 같은 **우리 버그**도 상태 코드가 없기 때문이다.
    """
    if isinstance(error, TimeoutError):
        return True
    return any(cls.__name__ in _TIMEOUT_CLASS_NAMES for cls in type(error).__mro__)


class OpenAIVLMClient(GeminiVLMClient):
    """Share prompts, validation, crop/side reviews and bounded retry policy.

    Only the transport, model and provider identity change. No Gemini network
    client is created, including for auxiliary analysis calls.
    """
    provider = "openai"

    @staticmethod
    def _to_part(image):
        # Keep the previous OpenAI adapter's data-URL input contract alongside
        # the PIL/file inputs used by the real serving pipeline.
        if isinstance(image, str) and image.startswith("data:image/"):
            import base64
            from google.genai import types
            header, encoded = image.split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("base64 image data URL required")
            return types.Part.from_bytes(data=base64.b64decode(encoded, validate=True),
                                         mime_type=header[5:-7])
        return GeminiVLMClient._to_part(image)

    def __init__(self, model: Optional[str] = None, *, client=None, **kwargs):
        from .openai_transport import OpenAIContentClient
        selected = model or CFG.openai_model
        if not selected or selected.startswith("gemini"):
            raise ValueError("OPENAI_MODEL must explicitly name an OpenAI model")
        transport = client if client is not None else OpenAIContentClient(
            timeout_ms=CFG.openai_request_timeout_ms)
        super().__init__(selected, client=transport, **kwargs)
        recall_default = '1' if os.getenv('ROUTING_RECALL_ASSETS_DIR') else '0'
        self.single_description_call = (selected == 'gpt-6-luna'
                                        and os.getenv('ROUTING_LUNA_SIX_FIELD_ENABLED', recall_default) == '1')
        if self.single_description_call:
            from .luna_search_description import VERSION, profile
            profile()
            self.description_prompt_version = VERSION

    def describe_people(self, image, boxes: list):
        if self.single_description_call:
            from .luna_search_description import describe
            return describe(self, image, boxes)
        return super().describe_people(image, boxes)


def build_vlm_client() -> BaseVLMClient:
    """CFG.vlm_provider에 따라 어댑터 생성. 실패 시 mock 폴백."""
    # 프롬프트 버전 오타는 폴백할 일이 아니다. 아래 try 밖에서 확인해 기동을 멈춘다.
    prompts.user_template(CFG.vlm_prompt_version)
    p = CFG.vlm_provider.lower()
    try:
        if p == "gemini":
            return GeminiVLMClient()
        if p == "openai":
            return OpenAIVLMClient()
    except Exception as e:  # 키/패키지 없음 등
        # 조용한 폴백은 프로덕션에서 runtime_guard가 기동을 막는다. 여기서는
        # "왜" 폴백했는지를 남긴다 — 가드가 잡은 뒤 원인을 찾는 유일한 단서다.
        log_warn("backend_fallback", "VLM 초기화 실패 → mock 폴백",
                 errorCode="VLM_BACKEND_INIT_FAILED", backend=p,
                 errorName=type(e).__name__, detail=str(e)[:300])
    return MockVLMClient()
