"""
컷 1개 → 분기 → 결과.  (도원 담당 VLM→검색의 오케스트레이터)

설계 결정 반영:
  · VLM 태그 = shot + 사람 수 (제어 신호). action/view/relationship는 매칭에 안 씀.
  · 매칭 = 스켈레톤 기하(knn_geometric). 태그 필터 없음.
  · 얽힘은 set-aware 검색 전까지 명시적 안전 폴백.
  · 추출실패·라이브러리 공백 = 거리/score 임계값으로 '저신뢰 → 폴백'.

흐름:
  VLM.analyze → shot · 사람 수 · 대략박스
    ├ shot=face      → skip  (얼굴 컷: 작가 직접)
    ├ shot=bust      → core  (실제로 관측된 상체 관절 검색)
    └ shot=full_half → core:
         [검출] + [VLM 사람 수 보정]  → 인물별 박스
         인물마다: 스켈레톤 추출 → 기하 kNN → BVH Top-K
         신뢰도: 추출 score 낮음 or Top-1 거리>임계 → 'low'(폴백/얽힘)
  사람 수 N → 결과 인물 N명 (각자 BVH 후보 또는 폴백)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from . import analysis_progress as progress
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .schema import VLMAnalysis, CutResult, Shot
from .config import CFG
from .vlm.client import build_vlm_client, BaseVLMClient
from .detect import MockDetector, reconcile, reconcile_count
from .pose import build_pose_model
from .pose_rescue import parse_rescue_request, rescue_slots
from .arm_contact_correction import find_elbow_wrist_swap
from .routing import route
from .descriptor import build_slot_descriptors
from .person_tags import apply_person_tags
from .hand_shapes import apply_hand_shapes
from .hand_scope import is_head_only_output
from .logging_setup import log_info, log_warn
from .vlm import prompts
from .body_scope import BodyScope, detect_scope, refine_scope_from_description
from .refine_policy import structural_refine_allowed
from .dynamic_refine import dynamic_refine_candidates
from .search import PositionSearchIndex, candidate_stability, knn_geometric, knn_upper_body
from .pose_quarantine import load_pose_quarantine
from .tracing import span
from .search_routing import (
    RoutingConfig,
    assess_joint_evidence,
    assess_semantic_evidence,
    decide_route,
    not_requested_semantic,
)
from .semantic_search import SemanticQuery, build_semantic_searcher
from .skeleton_extraction import (
    apply_crop_result,
    assign_candidates,
    conservative_joint_mask,
    finalize_slot,
    select_crop_candidate,
)


_LOWER_DISTAL_JOINTS = np.asarray([13, 14, 15, 16], dtype=int)
_ARM_LIMBS = frozenset({"left_arm", "right_arm"})
_LEG_LIMBS = frozenset({"left_leg", "right_leg"})
_HUMANART_RESCUE_TOP_K = 5


@dataclass
class _SlotOutcome:
    descriptor: object
    candidates: list
    confidence: str
    reason: str | None
    stability: dict | None = None
    ab_elapsed_ms: float = 0.0
    hard_fallback: bool = False
    routing: dict | None = None
    semantic_candidates: list | None = None


def _result_slot_order(slot):
    return (
        float(slot.result_box.x1) if slot.result_box is not None else float("inf"),
        slot.slot_id,
    )


class Pipeline:
    def __init__(self, entries, vlm_client: BaseVLMClient | None = None,
                 detector=None, pose_model=None, body_matcher=None,
                 semantic_searcher=None, routing_config: RoutingConfig | None = None,
                 pose_generator=None, fullbody_search=None, skeleton_repairer=None):
        # 검색 행렬과 메타데이터가 실행 중 서로 어긋나지 않도록 같은 immutable
        # snapshot을 공유한다. 라이브러리 갱신은 새 Pipeline 생성 시 자동 반영된다.
        self.entries = tuple(entries)
        self.search_index = (
            PositionSearchIndex.build(self.entries)
            if CFG.position_search_vectorized else None
        )
        self.perspective_index = None
        self.perspective_index_status = "disabled"
        if CFG.pose_search_mode == "perspective":
            try:
                from .perspective_search import PerspectiveSearchIndex
                self.perspective_index = PerspectiveSearchIndex.build(self.entries)
                self.perspective_index_status = "ready"
            except (OSError, ValueError, ImportError, AssertionError, IndexError, KeyError):
                # No partial gallery: a missing/stale original BVH keeps the
                # whole original index usable. Never serve fabricated geometry.
                self.perspective_index_status = "library_unavailable"
                log_warn("perspective_search_index", status="legacy_fallback")
        self.body_matcher = body_matcher
        self.vlm = vlm_client or build_vlm_client()
        self.detector = detector or MockDetector()
        self.pose = pose_model or build_pose_model()
        # 04J-286 라우팅. 꺼져 있으면 아래 두 값은 읽지 않는다(기존 경로 그대로).
        self.routing_config = routing_config or RoutingConfig.from_env()
        self._semantic_searcher = semantic_searcher
        # Legacy generator injection. The fullbody API factory owns its own generator.
        # Generated research previews are NOT library candidates or refine bases.
        self._pose_generator = pose_generator
        self._fullbody_search = fullbody_search
        # Review extracted joints before choosing geometry vs semantic routing.
        # Auto-enable only on the new fullbody path; preserve legacy defaults.
        if skeleton_repairer is None and fullbody_search is not None:
            from .skeleton_repair import build_repairer
            skeleton_repairer = build_repairer(self.vlm)
        self.skeleton_repairer = skeleton_repairer or None

    @property
    def semantic_searcher(self):
        """시맨틱 검색기는 라우팅이 실제로 semantic을 고를 때 처음 만든다."""
        if self._semantic_searcher is None:
            self._semantic_searcher = build_semantic_searcher(
                library_pose_ids={entry.pose_id for entry in self.entries})
        return self._semantic_searcher

    # ---- 인물별 태그(기록용, 별도 호출) ----
    def _start_person_tags(self, image, img_w: int, img_h: int, vlm) -> None:
        """태그 호출을 백그라운드로 띄운다. 끄면(기본) 아무 일도 하지 않는다."""
        vlm._person_tags_future = None
        if not CFG.vlm_person_tags or vlm.num_people <= 0:
            return
        boxes = [
            None if box is None else (
                box.x1 / img_w, box.y1 / img_h, box.x2 / img_w, box.y2 / img_h)
            for box in vlm.approx_boxes[:vlm.num_people]
        ]
        # 박스 수가 인원수와 다르면 묻지 않는다. 길이가 어긋난 배열은 어차피 버려진다.
        if len(boxes) != vlm.num_people:
            return
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="person-tags")
        vlm._person_tags_future = executor.submit(copy_context().run, self.vlm.tag_people, image, boxes)
        executor.shutdown(wait=False)

    def _join_person_tags(self, vlm) -> None:
        """태그 호출 결과를 합친다. 늦거나 실패하면 태그 없이 간다."""
        future = getattr(vlm, "_person_tags_future", None)
        if future is None:
            return
        vlm._person_tags_future = None
        budget = max(0.1, CFG.vlm_person_tags_timeout_ms / 1000)
        try:
            payload = future.result(timeout=budget)
        except Exception as error:  # noqa: BLE001 - 분석을 막지 않는다
            log_warn("person_tags_join", status="failed", errorType=type(error).__name__)
            future.cancel()
            return
        apply_person_tags(vlm, payload)

    # ---- 인물별 손 모양(04J-290, 별도 호출) ----
    def _start_hand_shapes(self, image, img_w: int, img_h: int, vlm, *, scopes=None) -> None:
        """손 모양 호출을 백그라운드로 띄운다. 끄면(기본) 손은 기본값으로 나간다."""
        vlm._hand_shapes_future = None
        vlm._hand_shapes_person_indices = ()
        vlm._refine_contact_evidence = None
        if not CFG.vlm_hand_shapes or vlm.num_people <= 0:
            return
        boxes = [
            None if box is None else (
                box.x1 / img_w, box.y1 / img_h, box.x2 / img_w, box.y2 / img_h)
            for box in vlm.approx_boxes[:vlm.num_people]
        ]
        if len(boxes) != vlm.num_people:
            return
        scopes = scopes or {}
        indices = []
        for index in range(vlm.num_people):
            scope = scopes.get(index, detect_scope(vlm, index))
            if not is_head_only_output(scope.detected, scope.source):
                indices.append(index)
        if not indices:
            return
        vlm._hand_shapes_person_indices = tuple(indices)
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand-shapes")
        vlm._hand_shapes_future = executor.submit(copy_context().run, self.vlm.read_hands, image, [boxes[i] for i in indices])
        executor.shutdown(wait=False)

    def _join_hand_shapes(self, vlm) -> None:
        """손 모양 결과를 합친다. 늦거나 실패하면 '물어봤지만 없음'으로 기록한다."""
        future = getattr(vlm, "_hand_shapes_future", None)
        if future is None:
            return
        vlm._hand_shapes_future = None
        budget = max(0.1, CFG.vlm_hand_shapes_timeout_ms / 1000)
        try:
            payload = future.result(timeout=budget)
        except Exception as error:  # noqa: BLE001 - 분석을 막지 않는다
            log_warn("hand_shapes_join", status="failed", errorType=type(error).__name__)
            future.cancel()
            payload = None
        apply_hand_shapes(vlm, payload, person_indices=vlm._hand_shapes_person_indices)
        from .refine_evidence import bind_hand_contact_evidence
        if getattr(vlm, "_refine_image_digest", None):
            vlm._refine_contact_evidence = bind_hand_contact_evidence(payload,
                vlm._hand_shapes_person_indices, image_digest=vlm._refine_image_digest,
                image_size=vlm._refine_image_size)

    # ---- 메인 ----
    def process_cut(self, image, img_w: int = 512, img_h: int = 768,
                    rescue_request=None, *, prepare_search_observations=None) -> CutResult:
        from .analysis_budget import analysis_budget
        with analysis_budget():
            progress.emit("analyzing")
            return self._process_cut_with_budget(
                image, img_w, img_h, rescue_request, prepare_search_observations)

    def _process_cut_with_budget(self, image, img_w, img_h, rescue_request, prepare_search_observations):
        result = self._process_cut(image, img_w, img_h, rescue_request, prepare_search_observations)
        if CFG.body_matching_mode != "off":
            from .experimental.body_matching.service import attach_body_matching
            attach_body_matching(self, image, result, CFG)
            execution = getattr(result, "_body_review_execution", None)
            if execution and result.body_matching:
                result.body_matching["parallel_review"] = execution
        return result

    def _process_cut(self, image, img_w, img_h, rescue_request, prepare_search_observations):
        rescue_request = parse_rescue_request(rescue_request)
        # 1) VLM: 러프 → 제어 신호(shot·사람수·대략박스)
        def analyze():
            with span("vlm"):
                return getattr(self.vlm, "analyze_for_pipeline", self.vlm.analyze)(image, img_w, img_h)

        # Full-body detection takes only pixels. Gemini still receives the
        # original image, and description requests still use the final boxes.
        initial = None
        if (prepare_search_observations is not None and self._fullbody_search is not None
                and getattr(self.pose, "self_detecting", False)
                and not callable(getattr(self.pose, "estimate_with_rescue_context", None))):
            def detect(snapshot):
                with span("pose_full"):
                    return self.pose.estimate(snapshot, None, img_w, img_h)

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-full") as worker:
                pending = worker.submit(copy_context().run, detect, image.copy())
                vlm = analyze()
                initial = pending.result()
        else:
            vlm = analyze()
        progress.emit("extracting", completed=("analyzing",), scene=progress.scene_observations(vlm))
        from .experimental.body_matching.integrated_review import finish_pipeline_review, abandon_pipeline_review
        from .description_prefetch import start_description_prefetch
        description_job = None
        pose_started = perf_counter()
        try:
            description_job = start_description_prefetch(
                self.vlm, image, vlm, img_w, img_h, fullbody=self._fullbody_search is not None)
            vlm._description_prefetch = description_job
            result = self._process_analyzed_cut(
                image, img_w, img_h, rescue_request, vlm, prepare_search_observations, initial)
            try:
                finish_pipeline_review(vlm, result, pose_started)
            except Exception as error:
                log_warn("body_review_join", status="failed", errorType=type(error).__name__)
            return result
        finally:
            if description_job is not None:
                description_job.close()
            # A failed pose path never waits for body review or accepts late writes.
            abandon_pipeline_review(vlm)

    def _process_analyzed_cut(self, image, img_w, img_h, rescue_request, vlm,
                              prepare_search_observations, initial=None):
        from .refine_evidence import enabled as refine_evidence_enabled
        from .refine_v3_runtime import image_digest, mode as refine_v3_mode
        vlm._refine_image_size = (img_w, img_h)
        vlm._refine_image_digest = (image_digest(image)
            if refine_evidence_enabled() or refine_v3_mode() == "shadow" else None)
        # 1-b) 인물별 태그는 **별도 호출**로 받는다(기록용). 분석 프롬프트를 건드리지
        #      않으므로 route·인원수·박스가 이 호출 때문에 달라질 수 없다.
        #      스켈레톤 추출과 겹쳐 돌려 지연을 숨긴다 — 결과는 descriptor를 만들기
        #      직전에 합친다(`_join_person_tags`).
        self._start_person_tags(image, img_w, img_h, vlm)
        # Fullbody descriptions can narrow an initial scope to head. Resolve
        # those first so a later head result never starts or joins hand work.
        if self._fullbody_search is None:
            self._start_hand_shapes(image, img_w, img_h, vlm)

        # 2) Shot 분기
        with span("route"):
            r = route(vlm)                  # "skip" | "bust" | "core"
        # A cut-level label must not hide a searchable person in a mixed shot.
        all_head = r == "skip" and all(
            detect_scope(vlm, i).detected in (None, BodyScope.HEAD)
            for i in range(vlm.num_people)
        )
        if all_head and self._fullbody_search is None:
            # Keep people/framing metadata even when search is not supported.
            # No pose inference, invented joints, or candidate generation here.
            assignment = assign_candidates(
                vlm.approx_boxes, [], img_w, img_h, CFG,
                expected_count=vlm.num_people,
            )
            slots = sorted(assignment.slots, key=lambda slot: (
                slot.result_box.x1 if slot.result_box else float("inf"),
                slot.slot_id,
            ))
            self._join_person_tags(vlm)
            self._join_hand_shapes(vlm)
            descs = build_slot_descriptors(vlm, slots)
            for desc in descs:
                desc.quality_reasons.append("head_search_unsupported")
            progress.emit(skipped=("extracting", "understanding", "searching", "refining", "ranking"))
            return CutResult(
                route=r, count_confidence="n/a", detector_count=0,
                vlm_count=vlm.num_people, descriptors=descs,
                person_candidates=[[] for _ in descs],
                person_confidence=["low" for _ in descs],
                notes=["두상 포즈 검색은 아직 지원하지 않습니다."],
                vlm_tags=vlm.stated_tags,
            )

        if getattr(self.pose, "self_detecting", False):
            return self._process_self_detecting(
                image, img_w, img_h, vlm, rescue_request,
                initial=initial,
                prepare_search_observations=prepare_search_observations,
            )

        # 3) 검출 + VLM 사람 수 보정 (개수 일치=신뢰도 신호)
        with span("detect"):
            det_boxes = self.detector.detect(image, img_w, img_h)
        with span("reconcile"):
            rec = reconcile(det_boxes, vlm)
        boxes = rec["boxes"]

        # 4) 사람 수 분기: RTM candidate → VLM 슬롯 배정 → 기하 검색
        with span("pose_full"):
            skeletons = self.pose.estimate(image, boxes, img_w, img_h)
        return self._process_slots(
            image, img_w, img_h, vlm, skeletons,
            detector_count=len(det_boxes), count_record=rec,
            rescue_request=rescue_request,
            prepare_search_observations=prepare_search_observations,
        )

    def _process_self_detecting(self, image, img_w: int, img_h: int,
                                vlm: VLMAnalysis, rescue_request, *,
                                prepare_search_observations=None, initial=None) -> CutResult:
        """RTMPose Body path: pose inference itself is the first detection pass."""
        rescue_context = None
        if initial is not None:
            skeletons = initial
        else:
            with span("pose_full"):
                skeletons, rescue_context = self._estimate_full_pose(image, img_w, img_h)
        with span("reconcile"):
            rec = reconcile_count(len(skeletons), vlm.num_people)
        return self._process_slots(
            image, img_w, img_h, vlm, skeletons,
            detector_count=rec["detector_count"], count_record=rec,
            rescue_request=rescue_request,
            rescue_context=rescue_context,
            prepare_search_observations=prepare_search_observations,
        )

    def _estimate_full_pose(self, image, img_w, img_h):
        estimate = getattr(self.pose, "estimate_with_rescue_context", None)
        if callable(estimate):
            return estimate(image, None, img_w, img_h)
        return self.pose.estimate(image, None, img_w, img_h), None

    def _process_slots(self, image, img_w: int, img_h: int,
                       vlm: VLMAnalysis, skeletons, detector_count: int,
                       count_record: dict, rescue_request,
                       rescue_context=None, *, prepare_search_observations=None) -> CutResult:
        """RTM candidate를 슬롯에 배정하고 필요한 슬롯만 crop 복구한다."""
        from .experimental.body_matching.integrated import enabled as integrated_enabled
        repair_options = {"recover_invalid": True} if integrated_enabled(CFG) else {}
        with span("slot_assignment"):
            assignment = assign_candidates(vlm.approx_boxes, list(skeletons),
                                           img_w, img_h, CFG,
                                           expected_count=vlm.num_people, **repair_options)
        for slot in assignment.slots:
            explicitly_visible = bool(
                slot.slot_origin == "vlm"
                and slot.slot_id < len(vlm.lower_body_visible)
                and vlm.lower_body_visible[slot.slot_id] is True
            )
            slot.lower_body_visibility_known = bool(
                explicitly_visible
                or (
                    slot.slot_origin == "vlm"
                    and slot.slot_id < len(vlm.lower_body_visibility_known)
                    and vlm.lower_body_visibility_known[slot.slot_id] is True
                )
            )
            slot.lower_body_observed = explicitly_visible
        notes = list(count_record["notes"])
        # 개수 신뢰도는 detector↔VLM 개수 일치라는 단일 신호다.
        # 박스/슬롯 품질은 notes와 인물별 품질로 분리해 기록한다.
        count_confidence = (
            "high" if detector_count == vlm.num_people else "low"
        )
        if assignment.invalid_vlm_box_reasons:
            notes.append(
                "VLM 박스 무효: " + ", ".join(assignment.invalid_vlm_box_reasons)
            )
        valid_vlm_slots = sum(
            slot.slot_origin == "vlm" and slot.vlm_box is not None
            for slot in assignment.slots
        )
        if valid_vlm_slots != vlm.num_people:
            notes.append(
                f"유효 VLM 슬롯 {valid_vlm_slots}개 != VLM 사람 수 {vlm.num_people}"
            )
        if assignment.unmatched_candidate_indices:
            notes.append(
                "승격하지 않은 RTM candidate: "
                + ",".join(map(str, assignment.unmatched_candidate_indices))
            )

        crop_attempts = 0
        recovered = 0
        crop_budget = 0

        def try_crop(slot, retry_reason: str) -> tuple[bool, bool]:
            """같은 슬롯에 단 한 번만 crop하고, 시도/개선 여부를 분리해 반환한다."""
            nonlocal crop_attempts, recovered
            if (slot.vlm_box is None or slot.retry_count >= 1
                    or crop_attempts >= crop_budget):
                return False, False
            crop_attempts += 1
            slot.retry_count += 1
            slot.retry_reason = retry_reason
            slot.reasons.append(f"crop_retry:{retry_reason}")
            started = perf_counter()
            with span("pose_crop"):
                crop_candidates = self.pose.estimate_crop_candidates(
                    image, slot.vlm_box, img_w, img_h
                )
            selected = select_crop_candidate(
                slot, crop_candidates, CFG, peer_slots=assignment.slots
            )
            slot.retry_elapsed_ms += (perf_counter() - started) * 1000.0
            if selected is None:
                slot.reasons.append("crop_no_improvement")
                return True, False
            apply_crop_result(slot, selected)
            recovered += 1
            return True, True

        # missing·소유권/몸통 suspect는 검색 전에 복구한다. 한쪽 사지만 의심되는
        # partial은 먼저 검색 안정성을 본 뒤, 실제로 불안정할 때만 아래에서 재시도한다.
        needs_crop = [
            slot for slot in assignment.slots
            if slot.vlm_box is not None and (
                slot.skeleton is None or slot.state in ("suspect", "invalid")
            )
        ]
        crop_budget = min(
            CFG.slot_crop_hard_cap,
            max(CFG.slot_crop_max_per_cut, len(needs_crop)),
        )
        severity = {"missing": 0, "invalid": 1, "suspect": 2}
        for slot in sorted(
            needs_crop,
            key=lambda item: (
                0 if item.skeleton is None else severity.get(item.state, 3),
                float(item.vlm_box.x1),
                float(item.vlm_box.y1),
                item.slot_id,
            ),
        ):
            try_crop(slot, "pre_search_suspect")

        with span("skeleton_finalize"):
            slots = [finalize_slot(slot, CFG) for slot in assignment.slots]
        with span("pose_rescue"):
            rescue = rescue_slots(
                slots, self.pose, image, img_w, img_h, CFG,
                request=rescue_request, rescue_context=rescue_context,
            )
        rescue_summary = rescue.to_trace()
        for slot in slots:
            if slot.rescue_trace:
                slot.rescue_trace["cut_summary"] = rescue_summary
        if rescue.triggered:
            notes.append(
                f"Human-Art 폴백 {rescue.trigger}: 대상 {rescue.target_count}명, "
                f"채택 {rescue.accepted}명"
                + (f", shadow 채택예정 {rescue.would_accept}명"
                   if rescue.stage == "shadow" else "")
                + f", {rescue.elapsed_ms:.1f}ms"
            )
            if rescue.error:
                notes.append(f"Human-Art 폴백 오류: {rescue.error}; current-X 결과 유지")
            if rescue.rejected_reasons:
                notes.append(
                    "Human-Art 폴백 거부: "
                    + ",".join(dict.fromkeys(rescue.rejected_reasons))
                )
        elif rescue_request.manual and rescue.stage == "off":
            notes.append("수동 Human-Art 폴백 요청 무시: cascade 비활성")
        elif rescue.rejected_reasons:
            notes.append(
                "Human-Art 폴백 요청 거부: "
                + ",".join(dict.fromkeys(rescue.rejected_reasons))
            )
        repair_trace = None
        if self.skeleton_repairer is not None:
            with span("skeleton_repair"):
                repair_trace = self.skeleton_repairer.repair(image, slots, img_w, img_h, CFG)
            if repair_trace.get("called"):
                notes.append(
                    f"Gemini 스켈레톤 보완 {repair_trace['status']}: "
                    f"수정 {len(repair_trace.get('repaired_slots') or [])}명, "
                    f"{repair_trace['elapsed_ms']:.0f}ms")
        progress.publish_focus(slots, img_w, img_h)
        early_people = []
        if len(slots) == 1:
            overlay = progress.skeleton_overlay(slots[0], img_w, img_h)
            early_people = [dict(personIndex=0, **({"skeleton": overlay} if overlay else {}))]
        progress.emit("understanding", completed=("extracting",), people=early_people)
        # The local crop models need no language features. Start them while
        # awaiting the description. Revalidate the input after arm correction.
        if prepare_search_observations is not None and len(slots) == 1 and self._fullbody_search is not None:
            preview = build_slot_descriptors(vlm, slots, image_size=(img_w, img_h))[0]
            prepare_search_observations([(0, preview)], speculative=True)
        threshold_scale = 0.7 if count_confidence == "low" else 1.0
        routing = None
        if CFG.search_routing_enabled or self._fullbody_search is not None:
            with span("search_routing"):
                routing = self._route_slots(image, img_w, img_h, vlm, slots)
            if repair_trace is not None:
                routing["summary"]["skeleton_repair"] = repair_trace
        if self._fullbody_search is not None:
            scopes = {}
            for slot in slots:
                if slot.slot_origin != 'vlm':
                    continue
                desc = build_slot_descriptors(vlm, [slot], image_size=(img_w, img_h))[0]
                decision = routing['decisions'].get(id(slot)) if routing else None
                scopes[slot.slot_id] = refine_scope_from_description(
                    desc.output_scope, decision.semantic.description if decision else None)
            self._start_hand_shapes(image, img_w, img_h, vlm, scopes=scopes)
        # Hybrid/semantic paths bypass _evaluate_slot; retain the same per-slot
        # hands there, with omitted head slots explicitly left not_requested.
        self._join_hand_shapes(vlm)
        from .refine_evidence import bind_analysis_evidence
        refine_image_sha = getattr(vlm, "_refine_image_digest", None)
        evidence_by_slot = (bind_analysis_evidence(vlm, slots, refine_image_sha,
                            (img_w, img_h)) if refine_image_sha else {})
        fullbody_inputs = {}
        search_evidence = getattr(self._fullbody_search, "search_evidence", None)
        if self._fullbody_search is not None and routing:
            for slot in slots:
                decision = routing["decisions"].get(id(slot))
                if decision is None:
                    continue
                corrected, arm_correction = (
                    self._correct_arm_contact(slot, decision) if search_evidence is not None
                    else (slot, None))
                desc = build_slot_descriptors(vlm, [corrected], image_size=(img_w, img_h))[0]
                desc.refine_evidence = evidence_by_slot.get(corrected.slot_id)
                if arm_correction is not None:
                    desc.quality_trace["arm_contact_correction"] = arm_correction
                desc.output_scope = refine_scope_from_description(
                    desc.output_scope, decision.semantic.description)
                fullbody_inputs[id(slot)] = (corrected, desc)
        if prepare_search_observations is not None and fullbody_inputs:
            # Bind observations to the same person indices used in the result.
            ordered = sorted(slots, key=lambda slot: _result_slot_order(
                fullbody_inputs[id(slot)][0] if id(slot) in fullbody_inputs else slot))
            prepare_search_observations([
                (index, fullbody_inputs[id(slot)][1])
                for index, slot in enumerate(ordered) if id(slot) in fullbody_inputs
            ])

        processed: list[tuple[object, _SlotOutcome]] = []
        for slot in slots:
            decision = routing["decisions"].get(id(slot)) if routing else None
            if id(slot) in fullbody_inputs:
                slot, desc = fullbody_inputs[id(slot)]
                evidence = {
                    "keypoints": slot.skeleton.keypoints.tolist() if slot.skeleton is not None else [],
                    "joint_mask": slot.evidence.valid_joint_mask.tolist() if slot.evidence is not None else [],
                    "joint_scores": slot.evidence.raw_scores.tolist() if slot.evidence is not None else [],
                    "coverage_class": desc.coverage_class,
                    "lower_body_observed": desc.lower_body_observed,
                    "person_count": len(slots),
                    "output_scope": desc.output_scope.detected.value if desc.output_scope.detected else None,
                    "output_scope_source": desc.output_scope.source,
                    # Post-retrieval mesh gate only; never feeds pose ranking.
                    "hand_presets": {side: getattr(desc.hands, side).preset
                                     for side in ('left', 'right')} if desc.hands else None,
                }
                if len(slots) == 1:
                    progress.emit(person=dict(personIndex=0,
                        observations=progress.observations(decision.semantic.description)))
                progress.start_search(routing)
                with progress.person_scope(0 if len(slots) == 1 else None, slot), span("fullbody_search"):
                    if search_evidence is not None and decision.joint.sufficient and not decision.joint.policy_block:
                        depth = search_evidence.observe_depth(image, slot.result_box, evidence)
                        if depth is not None:
                            evidence["search_depth"] = depth
                    review_options = {"review_geometry": True} if integrated_enabled(CFG) else {}
                    report = self._fullbody_search.search(decision, evidence, **review_options)
                bindings = dynamic_refine_candidates(
                    desc, slot, report, getattr(self._fullbody_search, 'camera', None))
                self._apply_refine_policy(desc, slot, "low", has_candidates=bool(bindings))
                desc.refine_candidates = bindings if desc.refine_allowed else []
                from .refine_v3_runtime import mode as refine_v3_mode
                if refine_v3_mode() == "shadow":
                    from .refine_v3_runtime import issue_for_slot
                    try:
                        desc._refine_v3 = issue_for_slot(desc, slot, report,
                            getattr(self._fullbody_search, 'camera', None),
                            image_sha256=refine_image_sha)
                    except (ValueError, TypeError, KeyError, OSError):
                        desc.quality_trace["refine_v3"] = {
                            "mode": "shadow", "applied": False, "reason": "binding_failed"}
                desc.quality_trace['dynamic_refine_candidate_count'] = len(desc.refine_candidates)
                desc.quality_trace["search_scope"] = "whole_library_pose"
                record = self._routing_record(decision, routing,
                    search_status=report["status"], search_backend=report["version"],
                    elapsed={"fullbody_search_ms": report["elapsed_ms"]},
                    candidates=report["selected"], search_reason=report["reason"])
                record["route"] = report["route"]
                record["fullbody_search"] = report
                desc.quality_reasons = list(dict.fromkeys(slot.reasons))
                processed.append((slot, _SlotOutcome(desc, [], "low", report["reason"],
                    hard_fallback=not bool(report["selected"] or report.get('basic_model')), routing=record)))
                continue
            if decision is not None and decision.route in ("semantic", "undetermined", "error") \
                    and decision.joint.policy_block is None:
                progress.start_search(routing)
                with progress.person_scope(0 if len(slots) == 1 else None, slot), span("routed_non_geometric"):
                    outcome = self._route_non_geometric(
                        vlm, slot, decision, routing, (img_w, img_h))
                outcome.descriptor.quality_reasons = list(dict.fromkeys(slot.reasons))
                processed.append((slot, outcome))
                continue
            progress.start_search(routing)
            geometric_started = perf_counter()
            with progress.person_scope(0 if len(slots) == 1 else None, slot), span("descriptor_search"):
                outcome = self._evaluate_slot(
                    vlm, slot, threshold_scale, (img_w, img_h),
                    search_image=image if len(slots) == 1 and vlm.num_people == 1 else None)
            if (outcome.stability is not None
                    and outcome.stability["status"] == "unstable"
                    and slot.retry_count == 0
                    and slot.skeleton_source != "fallback_full_image"):
                attempted, _ = try_crop(slot, "unstable_search")
                if attempted:
                    with span("skeleton_finalize"):
                        finalize_slot(slot, CFG)
                    with progress.person_scope(0 if len(slots) == 1 else None, slot), span("descriptor_search"):
                        outcome = self._evaluate_slot(
                            vlm, slot, threshold_scale, (img_w, img_h),
                            search_image=image if len(slots) == 1 and vlm.num_people == 1 else None)

            # crop 후에도 검색이 불안정하고 거리까지 coverage 임계 밖이면 자동 Top-5를
            # 책임질 수 없다. 거리가 임계 안이면 라이브러리 prior를 살려 soft fallback.
            if (outcome.stability is not None
                    and outcome.stability["status"] == "unstable"):
                threshold = slot.confidence_threshold
                too_far = bool(
                    not outcome.candidates or threshold is None
                    or outcome.candidates[0].distance > threshold
                )
                if slot.retry_count > 0 and too_far:
                    slot.state = "invalid"
                    slot.reasons.append("unstable_search_after_retry")
                    outcome.candidates = []
                    outcome.confidence = "low"
                    outcome.reason = (
                        "crop 후에도 검색 불안정+거리 임계 초과 → hard fallback"
                    )
                    outcome.hard_fallback = True
                    outcome.descriptor.skeleton_state = "invalid"
                    outcome.descriptor.refine_allowed = False
                    outcome.descriptor.skeleton = None
                    # 폐기한 스켈레톤의 무릎은 출력 범위 승격 근거도 될 수 없다.
                    if outcome.descriptor.quality_trace.pop(
                            "output_scope_promotion", None) is not None:
                        outcome.descriptor.output_scope = detect_scope(
                            vlm, slot.slot_id if slot.slot_origin == "vlm" else None)
                else:
                    outcome.confidence = "low"
                    outcome.reason = "보수적 mask에서 Top-5 불안정 → soft fallback"
                    self._apply_refine_policy(outcome.descriptor, slot, "low")
            if decision is not None:
                outcome.routing = self._routing_record(
                    decision, routing,
                    search_status="ok" if outcome.candidates else "no_result",
                    search_backend="geometric_knn",
                    elapsed={"geometric_search_ms": round(
                        (perf_counter() - geometric_started) * 1000.0, 3)},
                    candidates=[{"pose_id": c.pose_id, "view": c.view.value,
                                 "distance": round(float(c.distance), 6)}
                                for c in outcome.candidates],
                    search_reason=None if outcome.candidates else outcome.reason,
                    search_ran=decision.joint.policy_block is None,
                )
            outcome.descriptor.quality_reasons = list(dict.fromkeys(slot.reasons))
            processed.append((slot, outcome))

        processed.sort(key=lambda item: _result_slot_order(item[0]))
        for slot, outcome in processed:
            outcome.descriptor.refine_evidence = evidence_by_slot.get(slot.slot_id)
        descs = [outcome.descriptor for _, outcome in processed]
        if recovered:
            notes.append(
                f"슬롯 crop 재추론 {crop_attempts}회 중 {recovered}명 복원(저신뢰 유지)"
            )
        elif crop_attempts:
            notes.append(f"슬롯 crop 재추론 {crop_attempts}회, 개선 결과 없음")
        result = CutResult(
            route="core", count_confidence=count_confidence,
            detector_count=detector_count, vlm_count=vlm.num_people,
            descriptors=descs, notes=notes, vlm_tags=vlm.stated_tags,
        )
        for index, (slot, outcome) in enumerate(processed):
            candidates = outcome.candidates
            confidence = outcome.confidence
            reason = outcome.reason
            if outcome.stability is not None:
                angle = outcome.stability["top1_angle_distance"]
                angle_text = "n/a" if angle is None else f"{angle:.3f}"
                result.notes.append(
                    f"인물 {index}: stability={outcome.stability['status']} "
                    f"family_overlap={outcome.stability['family_overlap']}/5 "
                    f"top1_angle={angle_text} ab_knn={outcome.ab_elapsed_ms:.1f}ms"
                )
            result.person_candidates.append(candidates)
            result.person_confidence.append(confidence)
            if routing is not None:
                result.person_routing.append(outcome.routing)
                result.person_semantic_candidates.append(outcome.semantic_candidates or [])
            if (slot.state != "valid" or slot.slot_origin != "vlm"
                    or slot.skeleton_source != "full_image" or slot.reasons):
                details = ",".join(dict.fromkeys(slot.reasons)) or "none"
                result.notes.append(
                    f"인물 {index}: state={slot.state}, "
                    f"coverage={outcome.descriptor.coverage_class}, "
                    f"origin={slot.slot_origin}, "
                    f"reasons={details}"
                )
            if reason:
                result.notes.append(f"인물 {index}: {reason}")

        progress.publish_ranked(processed, img_w, img_h, routing, CFG.data_dir,
                                search_pending=prepare_search_observations is not None)
        result.candidates = result.person_candidates[0] if result.person_candidates else []
        if routing is not None:
            result.routing_summary = routing["summary"]
            routes = [record.get("route") for record in result.person_routing if record]
            result.notes.append(
                "검색 경로: " + ", ".join(
                    f"{name}={routes.count(name)}"
                    for name in ("hybrid", "geometric", "semantic", "undetermined", "error")
                    if routes.count(name)))
        low_count = result.person_confidence.count("low")
        result.notes.append(
            f"인물 {len(descs)}명 처리 (high={result.person_confidence.count('high')}, "
            f"low/폴백={low_count}, top_k={CFG.top_k_final})")
        return result

    # ---- 04J-286: 러프함 기반 인물별 검색 경로 ----
    @staticmethod
    def _correct_arm_contact(slot, decision):
        if (not decision.joint.sufficient or decision.joint.policy_block
                or not decision.semantic.valid or slot.skeleton is None or slot.evidence is None):
            return slot, None
        skeleton, evidence = slot.skeleton, slot.evidence
        correction = find_elbow_wrist_swap(
            skeleton.keypoints, evidence.valid_joint_mask, decision.semantic.description or {})
        if correction is None:
            return slot, None

        elbow, wrist = correction["elbow"], correction["wrist"]
        pair, reverse = [elbow, wrist], [wrist, elbow]
        keypoints, scores = skeleton.keypoints.copy(), skeleton.scores.copy()
        keypoints[pair], scores[pair] = keypoints[reverse], scores[reverse]
        raw_scores = evidence.raw_scores.copy()
        raw_scores[pair] = raw_scores[reverse]
        refine_mask = evidence.refine_valid_joint_mask
        if refine_mask is not None:
            # A relabeling must not make a previously excluded refine joint usable.
            refine_mask = refine_mask.copy()
            refine_mask[pair] = refine_mask[pair].all()
        return replace(slot,
                       skeleton=replace(skeleton, keypoints=keypoints, scores=scores),
                       evidence=replace(evidence, raw_scores=raw_scores,
                                        refine_valid_joint_mask=refine_mask)), correction

    def _route_slots(self, image, img_w: int, img_h: int, vlm: VLMAnalysis,
                     slots) -> dict:
        """전신 hybrid에서는 관절이 충분한 인물도 설명을 추출한다. 레거시는 부족할 때만."""
        rcfg = self.routing_config
        started = perf_counter()
        self._join_person_tags(vlm)
        joints = {}
        for slot in slots:
            desc = build_slot_descriptors(vlm, [slot], image_size=(img_w, img_h))[0]
            block = None
            if desc.output_scope.detected == BodyScope.HEAD and self._fullbody_search is None:
                block = "head_search_unsupported"
            elif vlm.relationship.is_entangled:
                block = "entangled_set_search_unavailable"
            joints[id(slot)] = assess_joint_evidence(slot, desc, img_h, rcfg,
                                                     policy_block=block)
        need = [slot for slot in slots
                if (self._fullbody_search is not None or not joints[id(slot)].sufficient)
                and joints[id(slot)].policy_block is None]
        semantics = {}
        describe = None
        describe_ms = 0.0
        if need:
            boxes = []
            for slot in need:
                # 관절이 부족한 슬롯의 스켈레톤 박스는 잡힌 점 몇 개만 감싸 실제 인물보다
                # 작을 수 있다. 설명 호출에는 VLM이 준 인물 박스를 우선 쓴다.
                box = slot.vlm_box or slot.result_box
                boxes.append(None if box is None else (
                    box.x1 / img_w, box.y1 / img_h, box.x2 / img_w, box.y2 / img_h))
            describe_started = perf_counter()
            with span("vlm_describe"):
                try:
                    from .description_prefetch import NOT_PREFETCHED
                    prefetch = getattr(vlm, "_description_prefetch", None)
                    describe = prefetch.consume(self.vlm, image, boxes,
                        [(slot.slot_origin, slot.slot_id) for slot in need]) if prefetch else NOT_PREFETCHED
                    if describe is NOT_PREFETCHED:
                        describe = self.vlm.describe_people(image, boxes)
                except Exception as error:  # noqa: BLE001 - 오류로 기록하고 진행
                    from .search_routing import DescribeOutcome
                    describe = DescribeOutcome(
                        "error", error_reason=f"describe_exception:{type(error).__name__}",
                        retryable=False)
            describe_ms = (perf_counter() - describe_started) * 1000.0
            prefetch = getattr(vlm, "_description_prefetch", None)
            if prefetch is not None and prefetch.status in ("used", "used_error"):
                describe_ms = prefetch.elapsed_ms
            for index, slot in enumerate(need):
                person_error = getattr(describe, "person_errors", {}).get(index)
                if person_error is not None or describe.status not in ("ok", "partial_error"):
                    semantics[id(slot)] = assess_semantic_evidence(
                        None, rcfg, vlm_error=(person_error or {}).get("error_reason")
                        or describe.error_reason or "unknown")
                else:
                    from .pose_relations import reconcile_sides
                    description=describe.descriptions.get(index)
                    if description and slot.skeleton is not None and slot.evidence is not None:
                        checks=reconcile_sides(description,slot.skeleton.keypoints,slot.evidence.valid_joint_mask)
                        if checks:description.laterality_review['joint_conflicts']=checks
                    semantics[id(slot)] = assess_semantic_evidence(
                        description, rcfg)
        progress.publish_focus_observations(slots, semantics)
        if len(slots) == 1:
            semantic = semantics.get(id(slots[0]))
            observed = progress.observations(semantic.description if semantic else None)
            if observed:
                progress.emit(person=dict(personIndex=0, observations=observed))
        decisions = {}
        for slot in slots:
            joint = joints[id(slot)]
            semantic = semantics.get(id(slot)) or not_requested_semantic(
                rcfg, "joint_sufficient" if joint.sufficient else
                f"policy_blocked:{joint.policy_block}")
            decisions[id(slot)] = decide_route(joint, semantic)
        summary = {
            "enabled": True,
            "people": len(slots),
            "describe": {
                "requested_people": len(need),
                "status": describe.status if describe is not None else "not_requested",
                "provider": getattr(describe, "provider", None),
                "prompt_version": getattr(self.vlm, 'description_prompt_version', prompts.POSE_DESCRIBE_VERSION)
                                  if need else None,
                "error_reason": getattr(describe, "error_reason", None),
                "retryable": getattr(describe, "retryable", None),
                "retry_after_seconds": getattr(describe, "retry_after_seconds", None),
                "attempts": getattr(describe,"attempts",0),
                "person_errors": getattr(describe,"person_errors",{}),
                "person_reports": getattr(describe,"person_reports",{}),
                "elapsed_ms": round(describe_ms, 3),
            },
            "routing_elapsed_ms": round((perf_counter() - started) * 1000.0, 3),
        }
        prefetch = getattr(vlm, "_description_prefetch", None)
        if prefetch is not None:
            summary["describe"]["prefetch"] = prefetch.report()
        return {"decisions": decisions, "summary": summary, "describe_ms": describe_ms}

    def _route_non_geometric(self, vlm: VLMAnalysis, slot, decision, routing,
                             image_size) -> _SlotOutcome:
        """semantic·undetermined·error 경로. 기하 검색은 돌리지 않는다."""
        desc = build_slot_descriptors(vlm, [slot], image_size=image_size)[0]
        route_name = decision.route
        slot.reasons.append(f"search_route:{route_name}")
        desc.quality_trace["search_scope"] = f"routed_{route_name}"
        # 기하 후보가 없으므로 refine 대상도 없다(조정할 베이스가 없음).
        self._apply_refine_policy(desc, slot, "low", has_candidates=False)
        desc.refinable_limbs = ()
        semantic_candidates: list = []
        generation = None
        search_status, backend, search_reason = "not_run", None, None
        elapsed: dict = {}
        if route_name == "semantic":
            from .search_routing import PoseDescription

            description = PoseDescription(**decision.semantic.description)
            query = SemanticQuery.from_description(
                description,
                generic_postures=self.routing_config.semantic_generic_postures,
                generic_actions=self.routing_config.semantic_generic_actions,
                min_body_matches=self.routing_config.semantic_min_body_observations,
            )
            with span("semantic_search"):
                search_started = perf_counter()
                try:
                    progress.record_descriptor_search(desc, "description")
                    result = self.semantic_searcher.search(query, top_k=CFG.semantic_top_k)
                except Exception as error:
                    from .semantic_search import SemanticSearchResult
                    result = SemanticSearchResult(
                        "error", reason=f"search_exception:{type(error).__name__}",
                        backend=getattr(self.semantic_searcher, "backend", "unknown"),
                        elapsed_ms=(perf_counter() - search_started) * 1000.0)
            search_status, backend, search_reason = result.status, result.backend, result.reason
            elapsed["semantic_search_ms"] = round(result.elapsed_ms, 3)
            semantic_candidates = [hit.to_dict() for hit in result.hits]
            reason = {
                "ok": f"관절 근거 부족 → 시맨틱 후보 {len(semantic_candidates)}개(참고용, refine 금지)",
                "no_result": "관절 근거 부족 → 시맨틱 경로였지만 검색 결과 없음",
                "error": f"관절 근거 부족 → 시맨틱 검색 실패({result.reason})",
            }.get(result.status, "시맨틱 경로")
            if self._pose_generator is not None and result.status == "no_result" and not result.hits:
                from .experimental.text_pose_generation import after_no_result
                # No full-body invention for explicitly cropped/head scopes or
                # existing entangled blocks; never repair a failed provider call.
                blocked = (decision.joint.policy_block is not None or
                           desc.output_scope.detected in (BodyScope.HEAD, BodyScope.HALF, BodyScope.BUST, BodyScope.SHOULDER_HEAD))
                with span("pose_generation_preview"):
                    generated = after_no_result(
                        self._pose_generator, description, search_status=result.status,
                        hit_count=len(result.hits), policy_block=blocked)
                generation = generated.to_dict()
                elapsed["pose_generation_ms"] = round(generated.elapsed_ms, 3)
                reason += f" → 생성 실험 {generated.status}(미리보기 전용, 자동 적용 금지)"
        elif route_name == "error":
            reason = (f"관절 근거 부족 + 자세 설명 VLM 호출 실패"
                      f"({decision.semantic.error_reason}) → 오류")
        else:
            reason = "관절·의미 근거 모두 부족 → 판단 불가(검색하지 않음)"
        if decision.semantic.status not in ("not_requested",):
            elapsed["describe_ms_cut"] = round(routing["describe_ms"], 3)
        outcome = _SlotOutcome(
            descriptor=desc, candidates=[], confidence="low", reason=reason,
            hard_fallback=True,
        )
        outcome.semantic_candidates = semantic_candidates
        outcome.routing = self._routing_record(
            decision, routing, search_status=search_status, search_backend=backend,
            elapsed=elapsed,
            candidates=[{"pose_id": hit["pose_id"], "score": hit["score"]}
                        for hit in semantic_candidates],
            search_reason=search_reason,
        )
        if generation is not None:
            outcome.routing["generation"] = generation
        return outcome

    def _routing_record(self, decision, routing, *, search_status: str,
                        search_backend, elapsed: dict, candidates: list,
                        search_reason=None, search_ran: bool = True) -> dict:
        record = decision.to_dict()
        if decision.semantic.status not in ("not_requested",) and \
                "describe_ms_cut" not in elapsed:
            elapsed = {**elapsed, "describe_ms_cut": round(routing["describe_ms"], 3)}
        record["search"] = {
            "status": search_status if search_ran else "not_run",
            "backend": search_backend if search_ran else None,
            "reason": search_reason,
            "top": candidates,
        }
        record["elapsed_ms"] = elapsed
        log_info(
            "search_routing",
            route=record["route"], reason=record["reason"],
            searchStatus=record["search"]["status"],
            searchBackend=record["search"]["backend"],
            candidateCount=len(candidates),
            jointSufficient=decision.joint.sufficient,
            jointReasons=",".join(decision.joint.reasons) or None,
            validBones=decision.joint.metrics.get("valid_bone_count"),
            torsoBones=decision.joint.metrics.get("torso_bone_count"),
            coverage=decision.joint.metrics.get("coverage_class"),
            semanticStatus=decision.semantic.status,
            semanticErrorReason=decision.semantic.error_reason,
            elapsedMs=elapsed,
        )
        return record

    def _apply_refine_policy(self, desc, slot, confidence: str,
                             has_candidates: bool = True) -> None:
        """검색 결정과 구조 품질을 /refine 입력 score에 끝까지 반영한다.

        새 클라이언트는 ``refine_allowed/refinable_limbs``를 읽고, 구버전은 scores만
        되돌려준다. 금지 상태에서 effective score를 0으로 만드는 하위호환 안전장치를
        유지해 어느 쪽도 suspect 스켈레톤을 refine하지 못하게 한다. v2가 검색
        거리/순위를 gate로 쓰지 않더라도 조정할 base candidate 존재는 필수다.
        """
        evidence = slot.evidence
        if CFG.refine_v2_enabled:
            configured_limbs = {"left_arm", "right_arm"}
            if CFG.refine_v2_lower_body:
                configured_limbs.update({"left_leg", "right_leg"})
        else:
            configured_limbs = (
                {"left_arm", "right_arm"}
                if CFG.refine_limbs.lower() == "arms"
                else {"left_arm", "right_arm", "left_leg", "right_leg"}
            )
        evidence_limbs = (
            evidence.refinable_limbs if evidence is not None else ()
        )
        if evidence is not None and not CFG.refine_v2_enabled:
            # foreshortening soft eligibility는 v2.3 전용이다. v1에서 REFINE_LIMBS=all을
            # 켠 기존 평가도 검색 mask 기준 하체 동작을 그대로 유지한다.
            evidence_limbs = tuple(
                limb for limb in evidence_limbs
                if limb not in evidence.foreshortened_limbs
            )
        refinable_limbs = tuple(
            limb for limb in evidence_limbs if limb in configured_limbs
        )
        if not desc.lower_body_observed:
            refinable_limbs = tuple(
                limb for limb in refinable_limbs
                if limb not in {"left_leg", "right_leg"}
            )
        structural_allowed = bool(
            evidence is not None
            and structural_refine_allowed(
                skeleton_state=slot.state,
                coverage_class=evidence.coverage_class,
                refinable_limbs=refinable_limbs,
                slot_origin=slot.slot_origin,
                skeleton_source=slot.skeleton_source,
            )
        )
        # v1은 검색 confidence까지 실행 게이트로 사용한다. v2는 검색 거리/순위가
        # 낮다는 이유만으로 차단하지 않고, 스켈레톤·소유권·coverage 안전성만 본다.
        allowed = bool(
            has_candidates
            and (
                structural_allowed if CFG.refine_v2_enabled else bool(
                    confidence == "high" and structural_allowed
                    and (slot.state == "valid" or slot.search_stability == "stable")
                )
            )
        )
        search_trace = desc.quality_trace.get("perspective_search", {})
        # Keep existing v2 structural gates. Only an incomplete camera binding
        # blocks refine; low search confidence is already not a v2 gate.
        if search_trace.get("applied") and not search_trace.get("refine_context_ready"):
            allowed = False
            desc.quality_trace["refine_policy_block"] = "perspective_camera_unverified"
        desc.refine_allowed = allowed
        desc.refinable_limbs = refinable_limbs
        desc.quality_trace["lower_body_observed"] = bool(
            desc.lower_body_observed
        )
        if not desc.lower_body_observed:
            desc.quality_trace["lower_body_policy"] = "all_lower_frozen"
        desc.quality_trace["refine_policy"] = (
            "v2_structural" if CFG.refine_v2_enabled else "v1_search_and_structural"
        )
        if not has_candidates:
            desc.quality_trace["refine_policy_block"] = "no_candidates"
        if desc.skeleton is not None and evidence is not None:
            desc.skeleton.scores = (
                evidence.refine_scores if allowed
                else np.zeros(17, dtype=np.float32)
            )

    def _evaluate_slot(self, vlm: VLMAnalysis, slot, threshold_scale: float,
                       image_size: tuple[int, int] | None = None,
                       search_image=None) -> _SlotOutcome:
        """한 슬롯의 masked 검색·A/B 안정성·refine 정책을 한 번에 계산한다."""
        # 태그 호출이 아직 안 끝났으면 여기서 합친다. 두 번째 슬롯부터는 바로 지나간다.
        self._join_person_tags(vlm)
        self._join_hand_shapes(vlm)
        desc = build_slot_descriptors(vlm, [slot], image_size=image_size)[0]
        if desc.output_scope.detected == BodyScope.HEAD:
            slot.reasons.append("head_search_unsupported")
            desc.skeleton = None
            desc.feature = None
            desc.quality_trace["search_scope"] = "head_unsupported"
            self._apply_refine_policy(desc, slot, "low", has_candidates=False)
            desc.refinable_limbs = ()
            return _SlotOutcome(
                descriptor=desc, candidates=[], confidence="low",
                reason="두상 방향용 관측·색인 미지원 → 안전 폴백", hard_fallback=True,
            )
        # Human-Art는 current-X의 metric 실험값을 상속하지 않는다. 검증한 계약대로
        # 보수적 관절 mask + position 검색을 독립적인 단일 query로 실행한다.
        is_humanart_rescue = slot.skeleton_source == "fallback_full_image"
        search_metric = (
            "pos" if is_humanart_rescue else CFG.distance_metric.lower()
        )
        search_top_k = _HUMANART_RESCUE_TOP_K if is_humanart_rescue else None
        desc.distance_metric = search_metric
        if vlm.relationship.is_entangled:
            reason_code = "entangled_set_search_unavailable"
            if reason_code not in slot.reasons:
                slot.reasons.append(reason_code)
            slot.search_stability = "not_available"
            slot.rank_distance = None
            slot.confidence_threshold = None
            desc.search_stability = "not_available"
            desc.rank_distance = None
            desc.confidence_threshold = None
            desc.quality_trace.update({
                "search_scope": "entangled_set",
                "lower_body_visibility_known": bool(
                    slot.lower_body_visibility_known
                ),
                "lower_body_visibility_decision": reason_code,
                "evidence_valid_joint_mask": (
                    desc.valid_joint_mask.astype(bool).tolist()
                    if desc.valid_joint_mask is not None else []
                ),
                "search_valid_joint_mask": [],
                "distance_metric": desc.distance_metric,
                "rank_distance": None,
                "confidence_threshold": None,
                "search_stability": "not_available",
                "fallback_reason": reason_code,
            })
            self._apply_refine_policy(
                desc, slot, "low", has_candidates=False
            )
            # 세트 전체를 함께 푸는 검색/refine이 없는 현재에는
            # 개별 인물의 사지 허용 자체가 잘못된 신호가 된다.
            desc.refinable_limbs = ()
            return _SlotOutcome(
                descriptor=desc,
                candidates=[],
                confidence="low",
                reason=("얽힘 세트 검색 미구현 → "
                        "개별 solo 후보 대신 안전 폴백"),
                hard_fallback=True,
            )
        if desc.coverage_class == "upper_only":
            # This tier passes its own observed geometry checks, never the full
            # torso/IK gates. Ambiguous ownership cannot enter partial retrieval.
            candidates = []
            if (slot.state == "partial" and slot.slot_origin == "vlm"
                    and desc.feature is not None):
                progress.record_descriptor_search(desc, "upper_body")
                candidates = knn_upper_body(
                    self.entries, desc.feature, desc.valid_joint_mask,
                    search_index=self.search_index,
                )
            slot.rank_distance = candidates[0].distance if candidates else None
            slot.confidence_threshold = None
            slot.search_stability = "not_available"
            desc.distance_metric = "upper_pos"
            desc.rank_distance = slot.rank_distance
            desc.confidence_threshold = None
            desc.search_stability = slot.search_stability
            desc.quality_trace.update({
                "search_scope": "upper_body",
                "normalization": "shoulder_width_v1",
                "distance_metric": "upper_pos",
                "rank_distance": desc.rank_distance,
                "confidence_threshold": None,
                "candidate_count": len(candidates),
                "search_stability": "not_available",
            })
            self._apply_refine_policy(desc, slot, "low", has_candidates=bool(candidates))
            return _SlotOutcome(
                descriptor=desc, candidates=candidates, confidence="low",
                reason="관측된 어깨·팔 기준 참고 후보; 자동 보정 금지",
            )
        search_mask, search_scope, visibility_reason = self._search_mask_policy(
            desc, slot
        )
        desc.quality_trace.update({
            "search_scope": search_scope,
            "lower_body_visibility_known": bool(
                slot.lower_body_visibility_known
            ),
            "lower_body_visibility_decision": visibility_reason,
            "evidence_valid_joint_mask": (
                desc.valid_joint_mask.astype(bool).tolist()
                if desc.valid_joint_mask is not None else []
            ),
            "search_valid_joint_mask": (
                search_mask.astype(bool).tolist()
                if search_mask is not None else []
            ),
        })
        if visibility_reason and visibility_reason not in slot.reasons:
            slot.reasons.append(visibility_reason)
        candidates, confidence, reason = self._search_one(
            desc, slot.skeleton, threshold_scale=threshold_scale,
            query_valid_mask=search_mask, distance_metric=search_metric,
            top_k=search_top_k,
            search_image=search_image if search_scope == "full_body" else None,
        )
        threshold = CFG.fallback_threshold(
            search_metric, desc.coverage_class
        )
        if threshold is not None:
            threshold *= threshold_scale
        if desc.quality_trace.get("perspective_search", {}).get("applied"):
            threshold = None
        slot.confidence_threshold = threshold
        slot.rank_distance = candidates[0].distance if candidates else None
        desc.confidence_threshold = threshold
        desc.rank_distance = slot.rank_distance

        stability = None
        elapsed_ms = 0.0
        # 정상 full 슬롯에는 두 번째 kNN을 실행하지 않는다. 부분 관측에서 실제로
        # mask가 달라질 때만 pose-family 안정성을 진단한다.
        if (candidates and slot.evidence is not None
                and desc.coverage_class in ("full", "reduced")
                and slot.state in ("partial", "suspect")):
            conservative_mask = conservative_joint_mask(slot.evidence)
            if search_scope == "upper_body":
                conservative_mask[_LOWER_DISTAL_JOINTS] = False
            if not np.array_equal(conservative_mask, search_mask):
                started = perf_counter()
                conservative_candidates = knn_geometric(
                    self.entries, desc.feature,
                    query_valid_mask=conservative_mask,
                    search_index=self.search_index,
                    metric=search_metric,
                )
                stability = candidate_stability(
                    candidates, conservative_candidates, self.entries,
                    CFG.slot_stability_top1_angle_max,
                )
                elapsed_ms = (perf_counter() - started) * 1000.0
                slot.search_stability = stability["status"]
                desc.search_stability = stability["status"]
                if stability["status"] == "stable":
                    if (slot.state == "partial" and threshold is not None
                            and candidates[0].distance <= threshold):
                        confidence = "high"
                        reason = None
                    else:
                        confidence = "low"
                        reason = "소유권 의심/거리 임계 초과 → 베이스 Top-5만 제공"
                elif stability["status"] == "ambiguous":
                    confidence = "low"
                    reason = "보수적 mask에서 Top-5 모호 → 베이스 Top-5만 제공"
                else:
                    confidence = "low"
                    reason = "보수적 mask에서 Top-5 불안정 → crop 검토"
        if stability is None:
            slot.search_stability = (
                "not_required" if slot.state == "valid" else "not_available"
            )
            desc.search_stability = slot.search_stability

        desc.quality_trace.update({
            "distance_metric": desc.distance_metric,
            "search_top_k": (
                search_top_k if search_top_k is not None else CFG.top_k_final
            ),
            "candidate_count": len(candidates),
            "rank_distance": desc.rank_distance,
            "confidence_threshold": desc.confidence_threshold,
            "search_stability": desc.search_stability,
            "family_overlap": (stability["family_overlap"]
                               if stability is not None else None),
            "top1_angle_distance": (stability["top1_angle_distance"]
                                    if stability is not None else None),
            "ab_knn_elapsed_ms": round(float(elapsed_ms), 3),
        })

        # provisional·모호한 소유권·crop 복구는 거리와 무관하게 high가 될 수 없다.
        if (slot.slot_origin == "rtm_provisional" or slot.state == "suspect"
                or slot.skeleton_source in {"crop_retry", "fallback_full_image", "vlm_repair"}
                ) and confidence == "high":
            confidence = "low"
            reason = "복구/provisional/소유권 의심 → 베이스 Top-5만 제공"

        # 상체 검색 거리는 전신 coverage 임계값과 직접 비교할 수 없다. 또한 VLM과
        # 유효 다리 증거가 충돌한 경우에는 전신 순위를 보존하되 confidence만 낮춘다.
        if search_scope == "upper_body" and confidence == "high":
            confidence = "low"
            reason = "하체 비관측 합의 → 상체 기준 Top-5만 제공"
        elif visibility_reason == "lower_visibility_conflict_complete_leg" \
                and confidence == "high":
            confidence = "low"
            reason = "VLM 하체 비관측과 유효 다리 충돌 → 전신 Top-5만 제공"

        self._apply_refine_policy(
            desc, slot, confidence, has_candidates=bool(candidates)
        )
        return _SlotOutcome(
            descriptor=desc, candidates=candidates, confidence=confidence,
            reason=reason, stability=stability, ab_elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _search_mask_policy(desc, slot):
        """VLM은 prior로만 쓰고, 유효 다리가 있으면 전신 검색을 우선한다.

        명시적 VLM 비관측과 스켈레톤의 '완성 다리 없음'이 합의한 경우에만
        무릎·발목을 검색에서 제거한다. lineage 누락, 유효 다리와의 충돌, 상체
        불충분은 기존 mask를 그대로 사용한다.
        """
        if desc.valid_joint_mask is None:
            return None, "full_body", None
        evidence = slot.evidence
        if (slot.skeleton_source == "fallback_full_image"
                and evidence is not None):
            return (
                conservative_joint_mask(evidence),
                "humanart_conservative",
                None,
            )
        mask = np.asarray(desc.valid_joint_mask, dtype=bool).copy()
        if (not slot.lower_body_visibility_known
                or slot.lower_body_observed
                or evidence is None):
            return mask, "full_body", None

        valid_limbs = set(evidence.valid_limbs)
        if valid_limbs & _LEG_LIMBS:
            return mask, "full_body", "lower_visibility_conflict_complete_leg"

        upper_searchable = bool(
            "torso" in valid_limbs and valid_limbs & _ARM_LIMBS
        )
        if not upper_searchable:
            return mask, "full_body", "lower_visibility_upper_insufficient"

        mask[_LOWER_DISTAL_JOINTS] = False
        return mask, "upper_body", "lower_visibility_upper_agreement"

    # ---- 인물 1명: 스켈레톤 → 기하검색 → 신뢰도 판정 ----
    def _search_one(self, desc, skel, fallback_distance=None,
                    threshold_scale: float = 1.0,
                    query_valid_mask=None,
                    distance_metric=None, top_k=None, search_image=None):
        # 슬롯 품질 검사를 거친 경로에서는 전체 평균 score를 신뢰도 대용으로 쓰지 않는다.
        if skel is None or desc.feature is None or desc.coverage_class == "insufficient":
            return [], "low", "스켈레톤 추출 실패 → 폴백(작가)"
        if desc.valid_joint_mask is None and \
                float(np.mean(skel.scores)) < CFG.min_skeleton_score:
            return [], "low", "스켈레톤 추출 실패 → 폴백(작가)"

        progress.record_descriptor_search(desc, "upper_body" if desc.quality_trace.get("search_scope") == "upper_body" else "pose")
        if query_valid_mask is None:
            query_valid_mask = desc.valid_joint_mask
        desc.quality_trace["perspective_search"] = {
            "applied": False, "reason": self.perspective_index_status,
        }
        if (CFG.pose_search_mode == "perspective"
                and CFG.refine_v2_enabled  # v1 keeps its original search/confidence gates
                and self.perspective_index is not None
                and search_image is not None
                and (distance_metric or CFG.distance_metric).lower() == "pos"
                and desc.coverage_class == "full"
                and desc.skeleton_state == "valid"
                and desc.skeleton_source == "full_image"
                and desc.slot_origin != "rtm_provisional"
                and query_valid_mask is not None):
            try:
                cands, trace = self.perspective_index.search(
                    skel.keypoints, query_valid_mask, search_image,
                    top_k=top_k or CFG.top_k_final,
                    quarantined_pose_ids=load_pose_quarantine(CFG),
                )
                desc.quality_trace["perspective_search"] = trace
                desc.distance_metric = 'perspective_pos'
                # Do not reinterpret a smaller optimized distance as stronger
                # detection/ownership evidence. Refine uses its v2 structural gates.
                return cands, "low", (
                    "원근 카메라 검색 후보; 신뢰도 미보정·refine은 관절/소유권 검사 적용"
                    if cands else "후보 없음 → 폴백"
                )
            except (ValueError, OSError, ImportError, RuntimeError, AssertionError, IndexError):
                desc.quality_trace["perspective_search"] = {
                    "applied": False, "reason": "camera_search_failed",
                }
                log_warn("perspective_search", status="legacy_fallback")
        elif self.perspective_index is not None:
            desc.quality_trace["perspective_search"]["reason"] = "unsupported_context"
        cands = knn_geometric(
            self.entries, desc.feature,
            top_k=top_k,
            query_valid_mask=query_valid_mask,
            search_index=self.search_index,
            metric=distance_metric,
        )
        if not cands:
            return [], "low", "후보 없음 → 폴백"

        # masked 평균은 coverage가 작을수록 작아지는 역설이 있으므로 sparse는 high 금지.
        if desc.coverage_class == "sparse":
            return cands, "low", "coverage=sparse → 베이스 Top-5만 제공(refine 금지)"

        metric = (distance_metric or CFG.distance_metric).lower()
        threshold = CFG.fallback_threshold(metric, desc.coverage_class)
        if fallback_distance is not None:
            threshold = fallback_distance
        if threshold is None:
            return cands, "low", f"coverage={desc.coverage_class} → high confidence 금지"
        threshold *= threshold_scale
        if cands[0].distance > threshold:
            return cands, "low", (f"Top-1 거리 {cands[0].distance:.2f} > "
                                  f"{threshold} → 저신뢰(폴백 권장)")
        # reduced/partial은 A/B 안정성 검사가 구현되기 전까지 안전하게 low로 둔다.
        if desc.coverage_class == "reduced" or desc.skeleton_state != "valid":
            return cands, "low", (
                f"state={desc.skeleton_state}, coverage={desc.coverage_class} "
                "→ 안정성 검사 전 베이스 Top-5만 제공"
            )
        return cands, "high", None
