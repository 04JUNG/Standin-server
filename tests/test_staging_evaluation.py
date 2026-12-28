import copy
from pathlib import Path
import pytest
from standin_eval.staging_compare import compare, report
from standin_eval.staging_live import assignments, candidate, refine_payload
from standin_eval.rubric_v32 import score_case
from tests.test_rubric_v32 import record


def result(state='match', scope='full_body'):
    row = record(scope); row['people'][0]['criteria']['head']['status'] = state
    return {'revision':'abc', 'contract':{'fixed':'v1'}, 'arms':{'search':[score_case(row)],'refine':[score_case(row)]}}


@pytest.mark.parametrize('old,new,label', [('mismatch','match','improved'),('match','mismatch','regressed'),
    ('uncertain','match','overlapping_uncertainty'),('match','match','unchanged'),
    ('unobservable','match','became_evaluable'),('match','not_run','became_excluded')])
def test_comparison_keeps_uncertainty_and_exclusion(old,new,label):
    value = compare(result(new),result(old))
    assert value['arms']['search']['changes'][0]['change'] == label
    expected = 0 if old=='unobservable' or new=='not_run' else 1
    assert value['arms']['search']['scopes']['full_body']['paired'] == expected


def test_contract_drift_is_not_improvement():
    before = result(); after = result(); after['contract']['fixed']='v2'
    with pytest.raises(ValueError,match='contract changed'): compare(after,before)


def test_first_run_baseline_report(tmp_path):
    value = report(tmp_path,result())
    assert value['status']=='baseline_created'
    assert (tmp_path/'report.html').is_file()


def test_dynamic_no_result_cannot_fall_back_to_legacy():
    assert candidate({'dynamic_search':{'selected':[]},'candidates':[{'pose_id':'legacy'}]}) is None


def test_dynamic_refine_requires_same_pose_binding():
    p={'dynamic_search':{'selected':[{'pose_id':'chosen'}]},'refine_candidates':[{'pose_id':'other'}]}
    assert candidate(p)['_refine_bound'] is False
    p['refine_candidates']=[{'pose_id':'chosen','view':'side','distance':.1}]
    assert candidate(p)['_refine_bound'] is True


def test_person_mapping_uses_boxes_not_response_order():
    c={'case_id':'C','expected_person_ids':['a','b'],'source_person_boxes':[
        {'reference_person_id':'a','box':[0,0,10,10]},{'reference_person_id':'b','box':[20,0,30,10]}]}
    people=[{'index':0,'box':[20,0,30,10]},{'index':1,'box':[0,0,10,10]}]
    assert assignments(c,people)['a']['index']==1
    c['source_person_boxes']=[]
    assert assignments(c,people)=={}


def test_refine_preserves_server_permissions():
    value=refine_payload({'refine_allowed':False,'lower_body_observed':False,'refine_v3':{'signed':'value'}},
                         {'pose_id':'p','view':'front','camera':{'rotation':[]},'distance':.5})
    assert value['refine_allowed'] is False
    assert value['lower_body_observed'] is False
    assert value['refine_v3']=={'signed':'value'}


def test_workflows_cannot_launch_paid_fixed50_evaluation():
    workflows=Path(__file__).resolve().parents[1]/'.github/workflows'
    for path in [*workflows.glob('*.yml'), *workflows.glob('*.yaml')]:
        text=path.read_text()
        for entrypoint in ('run_staging_evaluation_ci.py', 'standin_eval.staging_live',
                           'standin-staging-fixed50-evaluation', 'STAGING_EVAL_ENABLED'):
            assert entrypoint not in text, (path.name, entrypoint)


@pytest.mark.parametrize('shards', [1, 3])
def test_live_fifty_cut_pipeline_with_injected_services(tmp_path, monkeypatch, shards):
    import types
    from standin_eval import staging_live as live
    from standin_eval.util import write_json, read_json, sha256_file
    import src.refine_thumbnail as thumbnails
    package=tmp_path/'package'; package.mkdir(); (package/'input.png').write_bytes(b'image')
    cases=[{'case_id':f'C{i:03}', 'input':{'path':'input.png','sha256':sha256_file(package/'input.png')},
            'expected_person_ids':[f'P{i}'], 'framing':'full_body'} for i in range(50)]
    write_json(package/'dataset-manifest.json',{'cases':cases})
    calls={'source':0,'compare':0,'refine':0}
    def request(url,**kwargs):
        if url.endswith('/refine'):
            calls['refine']+=1
            return 200,b'',{'refined':True,'bvh':'refined','reason':'ok'}
        return 200,b'',{'inference_metadata':{'deployment_version':'abc'},'people':[
            {'index':0,'refine_allowed':True,'keypoints':[[0,0]]*17,'scores':[1]*17,
             'candidates':[{'pose_id':'p','view':'front','distance':.1}]}]}
    def judge(prompt,source,final):
        keys=('right_arm','left_arm','right_leg','left_leg','torso','head','action')
        if final is None:
            calls['source']+=1
            return {'criteria':{k:{'description':'target','visibility':'observable'} for k in keys}}
        calls['compare']+=1
        return {'criteria':{k:{'reason':'comparison','status':'match'} for k in keys}}
    monkeypatch.setattr(live,'_request_json',request)
    monkeypatch.setattr(live,'_fetch_binary',lambda *a,**k:(200,b'base'))
    monkeypatch.setattr(live,'GeminiRubricJudge',lambda *a:judge)
    monkeypatch.setattr(thumbnails,'ConverterThumbnailRenderer',lambda *a,**k:types.SimpleNamespace(render=lambda s:types.SimpleNamespace(data=b'png')))
    monkeypatch.setenv('EVAL_DATA_SHA256','dataset')
    monkeypatch.setenv('EVAL_CONTRACT_VERSION','v1')
    output=tmp_path/'report'
    if shards == 1:
        output.mkdir()
        assert live.execute(package,output,'abc','fake')
    else:
        from standin_eval.staging_merge import merge_fragments
        fragments=[]
        for index in range(shards):
            fragment=tmp_path/f'shard-{index}'; fragment.mkdir()
            assert live.execute(package,fragment,'abc','fake',shard_index=index,shard_count=shards)
            fragments.append(fragment)
        merge_fragments(fragments,output)
    assert calls=={'source':50,'compare':100,'refine':50}
    current=read_json(output/'result.json')
    assert len(current['arms']['search'])==50
    assert current['summaries']['refine']['scopes']['full_body']['mean_low']==100
    assert read_json(output/'completion.json')['complete']


def test_merge_rejects_missing_or_duplicate_cuts(tmp_path):
    from standin_eval.staging_merge import merge_fragments
    from standin_eval.util import write_json
    folder=tmp_path/'fragment'; folder.mkdir()
    value=result(); write_json(folder/'result.json',value)
    with pytest.raises(ValueError,match='50 disjoint'):
        merge_fragments([folder],tmp_path/'output')
    value['arms']['search']*=50
    write_json(folder/'result.json',value)
    with pytest.raises(ValueError,match='50 disjoint'):
        merge_fragments([folder],tmp_path/'output')


def test_numeric_search_camera_keeps_orientation_without_refine_binding():
    import numpy as np
    from standin_eval.staging_live import preview_rotation
    from src.refine_projection import search_rotation
    chosen=candidate({'dynamic_search':{'selected':[{'pose_id':'p',
        'camera':{'yaw':330,'pitch':-30,'distance':4.0}}]},'refine_candidates':[]})
    assert not chosen['_refine_bound']
    assert np.allclose(preview_rotation(chosen),search_rotation(330,-30))
    assert not np.allclose(preview_rotation(chosen),np.eye(3))


def test_real_judge_requests_pinned_schema_for_both_phases(monkeypatch,tmp_path):
    import json,types
    from standin_eval.rubric_judge import GeminiRubricJudge,TARGET_SCHEMA,REVIEW_SCHEMA
    from src.vlm.client import GeminiVLMClient
    configs=[]
    def generate(**kwargs):
        configs.append(kwargs['config'])
        return types.SimpleNamespace(text=json.dumps({}),model_version='fake',response_id='id')
    judge=object.__new__(GeminiRubricJudge); judge.model='fake'
    judge.client=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate))
    monkeypatch.setattr(GeminiVLMClient,'_to_part',lambda x:'image')
    judge('target',tmp_path/'original.png',None)
    judge('compare',tmp_path/'original.png',tmp_path/'final.png')
    for config, field, allowed in [(configs[0],'visibility',['observable','unobservable','uncertain']),
                                   (configs[1],'status',['match','mismatch','unobservable','uncertain','not_run'])]:
        schema=config.response_json_schema
        assert schema['required']==list(TARGET_SCHEMA['properties'])
        assert schema['additionalProperties'] is False
        for criterion in schema['properties'].values():
            assert criterion['properties'][field]=={'type':'string','enum':allowed}


def test_incomplete_saved_run_cannot_be_merged_as_baseline(tmp_path):
    from standin_eval.staging_merge import merge_fragments
    from standin_eval.util import write_json
    fragment = tmp_path/'fragment'
    value = result()
    value['arms']['search'] = [{'case_id': f'CB{i:03}'} for i in range(50)]
    write_json(fragment/'result.json', value)
    # First real shard's saved completion state (no private inputs or images).
    write_json(fragment/'completion.json', {'complete': False, 'failures': 6})
    with pytest.raises(ValueError, match='incomplete shard'):
        merge_fragments([fragment], tmp_path/'baseline')
    assert not (tmp_path/'baseline').exists()


@pytest.mark.parametrize('pose_id,camera', [
    ('UAL2__Farm_PlantSeed__p01_f0011_mirror', {'yaw': 330, 'pitch': -30, 'distance': 4.0}),
    ('gen_st_stairs__reach_fwd__hang__h0_m_r2_m', None),
])
def test_saved_failed_cut_selection_does_not_substitute_refinable_candidate(pose_id, camera):
    from standin_eval.staging_live import preview_rotation
    chosen = candidate({'dynamic_search': {'selected': [{'pose_id': pose_id, 'camera': camera}]},
                        'refine_candidates': [{'pose_id': 'different', 'view': 'front'}]})
    assert chosen['pose_id'] == pose_id
    assert not chosen['_refine_bound']
    rotation = preview_rotation(chosen)
    assert (rotation is None) == (camera is None)
