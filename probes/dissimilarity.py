import hashlib
import json
import os
from pathlib import Path

import modal


image = modal.Image.debian_slim(python_version='3.12').pip_install('numpy==2.2.6', 'scipy==1.15.3', 'torch==2.6.0', 'safetensors==0.5.3')
volume = modal.Volume.from_name('code-representations')
if modal.is_local():
    image = image.add_local_python_source('analysis', 'probes')
app = modal.App('heldout-probe-dissimilarity')
MODELS = ('gemma_4_12b', 'granite_4_1_8b', 'ministral_3_8b')


def setup(rows, groups):
    import numpy as np

    queries = np.array([i for i, row in enumerate(rows) if row['language']=='rust' and row['task_id'] in groups['test']])
    gallery = np.array([i for i, row in enumerate(rows) if row['language']!='rust'])
    assert len(queries)==60 and len(gallery)==1200
    query_tasks = [rows[i]['task_id'] for i in queries]
    same_task = np.array([[rows[q]['task_id']==rows[g]['task_id'] for g in gallery] for q in queries])
    same_algorithm = np.array([[rows[q]['algorithm_id']==rows[g]['algorithm_id'] for g in gallery] for q in queries])
    return {
        'queries': queries, 'gallery': gallery, 'query_tasks': query_tasks,
        'positive': same_task & same_algorithm, 'hard': same_task & ~same_algorithm, 'soft': ~same_task,
        'test_gallery': np.array([rows[i]['task_id'] in groups['test'] for i in gallery]),
    }


def measure(scores, indices, draws, test_only=True, distribution=False):
    import numpy as np

    allowed = indices['test_gallery'] if test_only else np.ones(scores.shape[1], dtype=bool)
    values = scores[:, allowed]
    masks = {key: indices[key][:, allowed] for key in ('positive', 'hard', 'soft')}
    counts = {key: mask.sum(axis=1) for key, mask in masks.items()}
    expected = {'positive': 6, 'hard': 6, 'soft': 168 if test_only else 1188}
    assert all((counts[key]==count).all() for key,count in expected.items())
    assert values.shape == (60, 180 if test_only else 1200)
    pos, hard, soft = [values[masks[key]].reshape(60, -1) for key in ('positive', 'hard', 'soft')]
    auc = lambda negative: ((pos[:, :, None]>negative[:, None, :])+.5*(pos[:, :, None]==negative[:, None, :])).mean(axis=(1,2))
    hard_worst = pos.min(axis=1)-hard.max(axis=1)
    soft_worst = pos.min(axis=1)-soft.max(axis=1)
    top = np.argsort(-values, axis=1, kind='stable')[:, :6]
    query_metrics = {
        'hard_auc': auc(hard), 'soft_auc': auc(soft),
        'positive_distance': (1-pos).mean(axis=1), 'hard_distance': (1-hard).mean(axis=1), 'soft_distance': (1-soft).mean(axis=1),
        'hard_mean_margin': pos.mean(axis=1)-hard.mean(axis=1), 'soft_mean_margin': pos.mean(axis=1)-soft.mean(axis=1),
        'strict_hard_rate': (hard_worst>0).astype(float), 'strict_soft_rate': (soft_worst>0).astype(float),
        'strict_all_rate': (np.minimum(hard_worst,soft_worst)>0).astype(float),
        'hard_worst_margin': hard_worst, 'soft_worst_margin': soft_worst,
        'mean_choice_accuracy': (pos.mean(axis=1)>hard.mean(axis=1)).astype(float),
        'recall6': np.take_along_axis(masks['positive'], top, axis=1).mean(axis=1),
        'hard_intrusions': np.take_along_axis(masks['hard'], top, axis=1).sum(axis=1),
        'soft_intrusions': np.take_along_axis(masks['soft'], top, axis=1).sum(axis=1),
    }
    tasks = sorted(set(indices['query_tasks']))
    assert len(tasks)==15
    task_masks = [np.array([name==task for name in indices['query_tasks']]) for task in tasks]
    assert all(mask.sum()==4 for mask in task_masks)
    output = {'queries': 60, 'gallery': values.shape[1], 'positives': 6, 'hard_negatives': 6, 'other_task_negatives': expected['soft'], 'task_order': tasks, 'metrics': {}}
    for key, value in query_metrics.items():
        task_values = np.array([value[mask].mean() for mask in task_masks], dtype=np.float64)
        low, high = np.quantile(task_values[draws].mean(axis=1), (.025,.975))
        output['metrics'][key] = {'mean': float(task_values.mean()), 'low': float(low), 'high': float(high), 'task_values': task_values.tolist()}
    if distribution:
        output['distances'] = {key: (1-value).ravel().tolist() for key,value in [('positive',pos),('hard',hard),('soft',soft)]}
    return output


@app.function(image=image, cpu=4, memory=8192, timeout=1800, max_containers=3, volumes={'/outputs': volume})
def analyze(model):
    os.environ['OPENBLAS_NUM_THREADS']='4'
    os.environ['OMP_NUM_THREADS']='4'
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from analysis.raw import MODELS as keys, load
    from probes.gemma import split_tasks

    torch.set_num_threads(4)
    volume.reload()
    rows, shards, manifest = load(model)
    groups = split_tasks(rows)
    if model=='gemma_4_12b':
        directory = Path('/outputs/global_algorithm_retrieval')/keys[model]/model
        journal = directory/'heldout_rust.jsonl'
        summary = json.loads((directory/'heldout_rust_summary.json').read_text())
        assert summary['split']==groups and summary['model_revision']==manifest['model_revision']
    else:
        directory = Path('/outputs/algorithmic_global_probes')/keys[model]/'code_only_code_mean_256d_400steps'
        journal = directory/'results.jsonl'
        summary = json.loads((directory/'summary.json').read_text())
        assert summary['split']==groups and summary['models'][model]['revision']==manifest['model_revision']
    payload = journal.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    records = [row for row in records if row['condition']=='code_only' and row['anchor']=='code_mean' and (model=='gemma_4_12b' or row['model']==model)]
    families = []
    for width in ([128,256] if model=='gemma_4_12b' else [256]):
        options = [row for row in records if row['dimension']==width]
        selected = max(options,key=lambda row:row['global']['validation_no_rust']['mean_recall'])
        setting = selected.get('setting_name','original')
        chosen = sorted([row for row in options if row.get('setting_name','original')==setting],key=lambda row:row['layer'])
        families.append({'dimension':width,'setting':setting,'selected_layer':selected['layer'],'rows':chosen})
    condition = manifest['conditions'].index('code_only')
    anchor = manifest['anchors'].index('code_mean')
    blocks=[]
    for path in shards:
        with safe_open(path,framework='pt',device='cpu') as stream:
            blocks.append(stream.get_slice('activations')[:,condition,anchor,:,:].float())
    cached=torch.cat(blocks)
    del blocks
    assert cached.shape==(1600,len(manifest['layers']),manifest['hidden_size'])
    assert torch.isfinite(cached).all() and (cached.norm(dim=-1)>0).all()
    indices=setup(rows,groups)
    query=torch.tensor(indices['queries'])
    gallery=torch.tensor(indices['gallery'])
    draws=np.random.default_rng(1729).integers(0,15,size=(1000,15))
    result=[]
    for family in families:
        entries=[]
        for config in family['rows']:
            layer=config['layer']
            with torch.inference_mode():
                raw=F.normalize(cached[:,manifest['layers'].index(layer)].contiguous(),dim=-1)
                weight_path=directory/config['weight_file']
                with safe_open(weight_path,framework='pt',device='cpu') as stream:
                    weight=stream.get_slice('weights')[config['weight_index'],:,:].float()
                assert weight.shape==(manifest['hidden_size'],family['dimension']) and torch.isfinite(weight).all()
                projected=F.normalize(raw@weight,dim=-1)
                raw_scores=(raw[query]@raw[gallery].T).numpy()
                probe_scores=(projected[query]@projected[gallery].T).numpy()
            item={'layer':layer,'weight_file':str(weight_path.relative_to('/outputs')),'weight_index':config['weight_index'],'weight_sha256':hashlib.sha256(weight.numpy().tobytes()).hexdigest()}
            regression={}
            for name,scores,reference in [('raw',raw_scores,config['raw_global']['test_rust_cross_language']),('probe',probe_scores,config['global']['test_rust_cross_language'])]:
                item[name]=measure(scores,indices,draws,True,layer==family['selected_layer'])
                complete=measure(scores,indices,draws,False)
                item[name+'_full_gallery']=complete
                current=complete['metrics']
                errors={key:abs(current[key]['mean']-reference[old]) for key,old in [('hard_auc','hard_pair_auc'),('positive_distance','mean_positive_distance'),('hard_distance','mean_hard_distance'),('soft_distance','mean_soft_distance'),('recall6','mean_recall')]}
                assert errors['hard_auc']<.005 and errors['recall6']<.005, (model,layer,name,errors)
                assert max(errors[key] for key in ('positive_distance','hard_distance','soft_distance'))<1e-4, (model,layer,name,errors)
                regression[name]=errors
            item['regression']=regression
            entries.append(item)
            print(json.dumps({'model':model,'dimension':family['dimension'],'layer':layer,'hard_auc':item['probe']['metrics']['hard_auc']['mean'],'soft_auc':item['probe']['metrics']['soft_auc']['mean']}),flush=True)
        result.append({key:value for key,value in family.items() if key!='rows'}|{'results':entries})
    return {
        'model':model,'model_id':manifest['model_id'],'model_revision':manifest['model_revision'],'dataset_key':keys[model],
        'condition':'code_only','anchor':'code_mean','split':groups,'journal_sha256':hashlib.sha256(payload).hexdigest(),
        'primary':'60 held-out Rust queries; 180 non-Rust gallery programs from the same 15 held-out tasks; 6 positives, 6 same-task other-algorithm hard negatives, 168 other-task negatives per query.',
        'secondary':'Same 60 queries, all 1200 non-Rust programs as gallery; reproduces the earlier cross-language metrics, then adds the new dissimilarity statistics.',
        'selection':'Checkpoint selection is unchanged. Original validation Recall@5 selects the loss-setting family and report layer; widths reported separately. No test-based tuning.',
        'bootstrap':{'samples':1000,'seed':1729,'unit':'task','tasks':15,'queries_per_task':4,'interval':'95% pointwise percentile'},
        'families':result,
    }


@app.local_entrypoint()
def main():
    target=Path(__file__).resolve().parents[1]/'results/probe_dissimilarity/metrics.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(target.read_text()) if target.exists() else {}
    jobs={model:analyze.spawn(model) for model in MODELS if model not in data}
    for model,job in jobs.items():
        data[model]=job.get()
        temporary=target.with_suffix('.pending.json')
        temporary.write_text(json.dumps(data,indent=2)+'\n')
        temporary.replace(target)
        print(json.dumps({'saved':model,'families':len(data[model]['families']),'path':str(target)}),flush=True)
