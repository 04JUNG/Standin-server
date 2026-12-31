"""Build recall evidence from a fresh rough and its recognized subjects."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
import json
import numpy as np
from rtmlib import RTMPose
from .aligned_clause_recall_probe import AlignedClauseIndex
from .aligned_clause_recall_probe import aligned_proposal
from .body_frame_recall_probe import BodyFrameIndex
from .body_frame_recall_probe import box_hypotheses
from .body_frame_recall_probe import profiles
from .bound_body_recall_probe import BoundBodyIndex
from .bound_body_recall_probe import description_roles
from .bound_body_recall_probe import geometry_support
from .clause_recall_probe import ClauseIndex
from .consensus_recall_probe import consensus
from .context_slot_probe import ContextSlots
from .continuous_camera_recall_probe import CameraRefitter
from .continuous_camera_recall_probe import model_names
from .continuous_camera_recall_probe import proposals
from .contrast_recall_probe import contrast_joints
from .crop_joints import CropJoints
from .dense_description_probe import index_text
from .description_recall_probe import DescriptionIndex
from .fitted_geometry import DepthObserver
from .fitted_geometry import FittedGeometry
from .limb_consensus_recall_probe import LimbConsensus
from .limb_consensus_recall_probe import OBSERVERS
from .limb_ink_recall_probe import LimbInkRanking
from .occluded_recall_probe import candidate_scores
from .occluded_recall_probe import expanded_camera
from .occluded_recall_probe import models_for
from .outline_ranking import OutlineRanking
from .outline_recall_probe import prepare_queries
from .outline_recall_probe import proposal_pool
from .pose_recall_probe import joint_hypotheses
from .pose_recall_probe import observation
from .pose_recall_probe import score_profiles
from .relational_projection_probe import RelationalProjection
from src.pose import _load_bgr
from src.search_routing import PoseDescription
from src.semantic_embedding import E5OnnxEncoder
from src.semantic_search import SemanticQuery
from .structured_search import StructuredIndex
from .verify_hypothesis_rank import prop_review_candidate
from .verify_hypothesis_rank import tilt_candidates
from .verify_hypothesis_rank import visual_candidates


def _configure_pose_session(model, threads=2):
    # RTMLib 0.0.15 creates a default session and exposes no session options.
    # Its default pool sees the host's CPU count, exceeding the container's
    # budget when crop inference overlaps the full-body search. Replace the
    # CPU session once at startup using the same local model and provider.
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    model.session = ort.InferenceSession(model.onnx_model, sess_options=options,
                                         providers=['CPUExecutionProvider'])


def observation_record(query, scores):
    return dict(joints=query['joint_mask'].tolist(), scores=query['joint_scores'].tolist(),
                keypoints=query['keypoints'].tolist(), profiles=scores)


def ranked(ids, scores, limit):
    order = np.argsort(-scores, kind='stable')
    return [[str(ids[i]), float(scores[i])] for i in order[:limit] if scores[i] > 0.]


class RecallObservations:
    def __init__(self, engine, assets, tags_path):
        self.camera = engine.camera
        self.ids = engine.camera.pose_ids
        self.positions = {pid: i for i, pid in enumerate(self.ids)}
        self.structured = StructuredIndex(engine)
        self.crop = CropJoints(assets.pose_manifest).model
        self.depth = DepthObserver(assets.depth_model)
        self.fitter = FittedGeometry(self.camera)
        self.steep = FittedGeometry(expanded_camera(self.camera))
        self.bends = RelationalProjection(self.camera, self.fitter)
        self.body_x = RTMPose(str(assets.body_model), model_input_size=(288, 384),
                              backend='onnxruntime', device='cpu')
        _configure_pose_session(self.crop.pose)
        self.crop._validate_live_signature()
        _configure_pose_session(self.body_x)
        _configure_pose_session(self.depth.model.model)
        self.body_frame = BodyFrameIndex(self.camera)
        self.camera_refitter = CameraRefitter(self.camera)
        self.limb_consensus = LimbConsensus(self.camera)
        records = json.loads(tags_path.read_text())['poses']
        self.lexical = DescriptionIndex(records)
        self.encoder = E5OnnxEncoder(str(assets.embedding_model), threads=3)
        self.documents = self.encoder.fit([index_text(row) for row in records])
        self.clauses = ClauseIndex(records, self.encoder)
        self.aligned = AlignedClauseIndex(records, self.encoder)
        self.bound = BoundBodyIndex(self.camera)
        self.context = ContextSlots(records)
        self.outline = OutlineRanking(self.camera)
        self.ink = LimbInkRanking(self.camera)

    def body_scores(self, description, *, lower):
        if not description:
            return None
        value = PoseDescription(**description)
        return self.structured.scores(SemanticQuery.from_description(value), value.to_dict(),
                                      legs_observed=lower, refine_arms=True)

    def bend_costs(self, record, *, allow_reverse=False):
        for part in ('upper', 'full'):
            costs = self.bends.costs(record, part)
            if costs is None:
                continue
            if allow_reverse:
                xy = np.asarray(record['keypoints'])
                ratio = np.linalg.norm(xy[5] - xy[6]) / max(np.ptp(xy[5:13, 1]), 1.)
                if ratio < .48:
                    alternate = self.bends.costs(record, part, reverse=True)
                    if alternate is not None:
                        costs = np.minimum(costs, alternate + .024)
            yield f'{part}_bend', costs

    def _fit_hypothesis(self, name, query, spatial):
        # Independent of language and candidate selection. Keep the original
        # raw order so ties and the voting stages use the same hypotheses.
        fits = tuple(score_profiles(self.fitter, query, spatial))
        bends = ()
        if name in ('original', 'tight_mirror', 'wide_mirror', 'rtmw', 'tight_contrast', 'consensus'):
            bends = tuple(self.bend_costs(observation_record(query, {}),
                                          allow_reverse=name not in ('tight_contrast', 'consensus')))
        return fits, bends

    def extract(self, people, path, *, previous=None):
        """Extract independent image observations and fit each as it arrives."""
        image, by_person = previous if previous is not None else (_load_bgr(str(path)), {})
        return image, {
            person['index']: by_person[person['index']] if person['index'] in by_person
            else self._extract_person(person, path, image)
            for person in people
        }

    def _extract_person(self, person, path, image):
        hypotheses, jobs = [], {}
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pose-fit") as pool:
            for name, query, spatial in joint_hypotheses(image, person, self.crop, self.depth, path):
                hypotheses.append((name, query, spatial))
                jobs[name] = pool.submit(copy_context().run, self._fit_hypothesis, name, query, spatial)
            contrast = contrast_joints(image, person, self.crop)
            if contrast is not None:
                jobs['tight_contrast'] = pool.submit(copy_context().run, self._fit_hypothesis,
                                                     'tight_contrast', contrast, None)
            detail = tuple(box_hypotheses(self.body_x, image, person.get('box'),
                                          person['lower_body_observed']))
            fits = {name: job.result() for name, job in jobs.items()}
        depth = self.depth.predict(path, person) if any(
            name == 'rtmw' for name, _, _ in hypotheses) else None
        return dict(hypotheses=tuple(hypotheses), contrast=contrast, detail=detail,
                    depth=depth, fits=fits)

    def joint_models(self, person, image, description, extracted, *, on_outline=None):
        lower = person['lower_body_observed']
        semantic = self.body_scores(description, lower=lower)
        # The earlier bend pass used only the upper-body semantic cues.
        relational = self.body_scores(description, lower=False) if lower else semantic

        def score(name, query, spatial, bend_semantic):
            result = extracted.get('fits', {}).get(name)
            fits, bends = result if result is not None else self._fit_hypothesis(name, query, spatial)
            measured = {kind: profiles(self.ids, costs, semantic, ()) for kind, costs in fits}
            measured.update({kind: profiles(self.ids, costs, bend_semantic, ()) for kind, costs in bends})
            return observation_record(query, measured)

        models = {name: score(name, query, spatial, relational)
                  for name, query, spatial in extracted['hypotheses']}
        outline_models = deepcopy(models)
        if on_outline is not None:
            on_outline(outline_models)
        strong = extracted['contrast']
        if strong is not None:
            models['tight_contrast'] = score('tight_contrast', strong, None, semantic)
        joint_consensus = consensus(models, image.shape[:2], lower)
        if joint_consensus is not None:
            models['consensus'] = score('consensus', joint_consensus, None, semantic)
        for name in models_for({'models': models}):
            for label, costs in candidate_scores(models[name], lower, self.fitter, self.steep):
                models[name]['profiles'][label] = profiles(self.ids, costs, semantic, ())
        return outline_models, models, semantic

    def detailed_models(self, models, person, image, language, semantic, extracted):
        models = deepcopy(models)
        lower = person['lower_body_observed']
        for name, detected in extracted['detail']:
            fits = {kind: profiles(self.ids, costs, semantic, ())
                    for kind, costs in score_profiles(self.fitter, detected, None)}
            models[name] = observation_record(detected, fits)
        if 'rtmw' in models:
            measured = extracted['depth']
            if measured is not None:
                xy, confidence, z, _ = measured
                detected = observation(xy, confidence, image.shape[:2], lower)
                if detected is not None and np.isfinite(z).all():
                    costs = self.body_frame.costs(detected, z, lower)
                    if costs is not None:
                        models['rtmw']['profiles']['body_frame'] = profiles(self.ids, costs, semantic, ())
        candidates = proposals(models, language)
        for name in model_names(models):
            for part in (('upper', 'full') if lower else ('upper',)):
                costs = self.camera_refitter.search(models[name], candidates, part)
                if costs is not None:
                    models[name]['profiles'][f'refit_{part}'] = profiles(self.ids, costs, semantic, ())
        candidates = proposals(models, language)
        costs = self.limb_consensus.search(models, candidates, lower)
        if costs is not None:
            reference = next(name for name in OBSERVERS if name in models)
            models[reference]['profiles']['limb_consensus'] = profiles(self.ids, costs, semantic, ())
        return models

    def text_profiles(self, description):
        fields = dict(text=description.get('search_text') or '', details=description.get('body_details') or '')
        fields['both'] = ' '.join(fields.values())
        language = {}
        for field, phrase in fields.items():
            sparse = self.lexical.search(phrase)
            if sparse is not None:
                language[field] = dict(top=ranked(self.lexical.ids, sparse, 40))
        fields['both'] = ' '.join(dict.fromkeys((fields['text'], fields['details']))).strip()
        for field, phrase in fields.items():
            if phrase:
                dense = self.documents @ self.encoder.encode(phrase)[0]
                top = [[str(self.clauses.ids[i]), round(float(dense[i]), 6)]
                       for i in np.argsort(-dense, kind='stable')[:70]]
                language[f'dense_{field}'] = dict(top=top)
        return language

    def add_text_cues(self, language, description, models, lower):
        scores = self.aligned.search(description)
        if scores is not None:
            top = [[pid, round(score, 6)] for pid, score in ranked(self.aligned.ids, scores, 70)]
            language['aligned_clauses'] = dict(top=top, proposal=aligned_proposal(top, models))
        physical = self.bound.search(description, lower)
        if physical is not None:
            support = np.zeros(len(self.ids), dtype=np.float32)
            for pid, value in geometry_support(models).items():
                support[self.positions[pid]] = value
            role_count = sum(map(len, description_roles(description, lower)))
            for field, values in (('bound_roles', physical), ('bound_joint_roles', .62 * physical + .38 * support)):
                top = [[pid, round(score, 6)] for pid, score in ranked(self.ids, values, 60)]
                language[field] = dict(top=top, role_count=role_count)

    def outline_profile(self, path, person, count, outline_models, language):
        result = {}
        queries = prepare_queries(self.outline, path, person, outline_models, count)
        if queries:
            costs = {}
            for pid in proposal_pool(outline_models, language):
                values = [value for query in queries if (value := self.outline.cost(query, pid)) is not None]
                if values:
                    costs[pid] = min(values)
            result['outline'] = dict(top=[[pid, round(float(np.exp(-4 * costs[pid])), 6)]
                                           for pid in sorted(costs, key=costs.get)])
        return result

    def ink_profile(self, image, person, count, occluded, language):
        result = {}
        if count == 1:
            raster = self.ink.prepare(image, person.get('box'))
            if raster is not None:
                pool = [pid for pid in proposal_pool(occluded, language) if pid in self.positions]
                costs = {}
                for name in models_for({'models': occluded}):
                    for pid, cost in self.ink.score(raster, occluded[name], pool,
                                                    person['lower_body_observed']).items():
                        costs[pid] = min(costs.get(pid, float('inf')), cost)
                result['limb_ink'] = dict(top=[[pid, round(float(np.exp(-7 * costs[pid])), 6)]
                                                for pid in sorted(costs, key=costs.get)])
        return result

    def observe(self, cut, path, prop_hits=(), *, extracted=None):
        if extracted is None:
            extracted = self.extract(cut['people'], path)
        image, by_person = extracted
        result = {name: {} for name in ('hypotheses', 'language', 'visual', 'tilt', 'prop_review',
                                        'contextual', 'heads', 'detected_props')}
        people = cut['people']
        for person in people:
            i = person['index']
            raw = person['dynamic_search']['description_evidence'].get('description') or {}
            cues = by_person[i]
            text = self.text_profiles(raw)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-outline") as pool:
                def start_outline(models):
                    nonlocal outlines
                    outlines = pool.submit(copy_context().run, self.outline_profile,
                                           path, person, len(people), models, text.copy())

                outlines = None
                _, occluded, semantic = self.joint_models(person, image, raw, cues, on_outline=start_outline)
                ink = self.ink_profile(image, person, len(people), occluded, text)
                for field, scores in self.clauses.search(raw):
                    text[field] = dict(top=[[pid, round(score, 6)] for pid, score in ranked(self.clauses.ids, scores, 70)])
                detailed = self.detailed_models(occluded, person, image, text, semantic, cues)
                appearance = {**outlines.result(), **ink}
            self.add_text_cues(text, raw, detailed, person['lower_body_observed'])
            result['hypotheses'][i] = occluded
            result['language'][i] = text
            result['visual'][i] = visual_candidates(appearance, detailed)
            result['tilt'][i] = tilt_candidates(appearance, detailed)
            result['prop_review'][i] = prop_review_candidate(person, detailed)
            result['contextual'][i] = (self.context.propose(raw, text)
                                       or self.context.fallback(raw, text, detailed))
            result['heads'][i] = self.context.head_only(person, raw, text, detailed)
            if len(people) == 1:
                result['detected_props'][i] = self.context.detected_prop(person, raw, text, detailed, prop_hits)
        return result
