import collections, csv, hashlib, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

BASE = Path('/project2/yzhao010_1531/csci_699_new_arch')
OUT = Path('/scratch1/kbali/donut-audit-20261101')
OUT.mkdir(parents=True, exist_ok=True)
ROOT = BASE/'kbali-donut-worktree'
sys.path.insert(0,str(ROOT/'src'))
from data import load_processed_rows
from stages.donut_attack import _load_eligible_baseline
from normalization import normalize_receipt_total

specs = [('kbali-donut-worktree','donut_paper_full_validation_v1'),
         ('kbali-donut-worktree','donut_paper_full_eps8_16_validation_v1'),
         ('kbali-donut-eps2-4-worktree','donut_paper_full_eps2_4_validation_v1')]
reports=[]; combined=[]; errors=[]; rows_cache={}; code_hashes={}
def check(condition, message):
    if not condition: errors.append(message)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
for tree, name in specs:
    root=BASE/tree; run=root/'outputs/donut_attack'/name
    config=json.loads((run/'config.json').read_text()); config_hash=digest(run/'config.json')
    baseline=_load_eligible_baseline(config,root)
    wanted=set(baseline.index)
    rows=load_processed_rows(root,'validation',wanted)
    rows_cache[tree]=rows
    expected={(rid,float(e)) for rid in wanted for e in config['attack']['epsilons_255']}
    paths=sorted(run.glob('shards/worker_*/records/*.json'))
    pairs=[]; records=[]; assignments=[]
    for worker in range(5):
        shard=run/'shards'/f'worker_{worker:02d}'
        marker=json.loads((shard/'WORKER_COMPLETE.json').read_text())
        ids=(run/'assignments'/f'worker_{worker:02d}.txt').read_text().splitlines()
        assignments+=ids
        count=len(list((shard/'records').glob('*.json')))
        check(marker['completed_records']==count==len(ids)*len(config['attack']['epsilons_255']),f'{name}: worker count {worker}')
    check(len(assignments)==len(set(assignments)) and set(assignments)==wanted,f'{name}: assignment coverage')
    for p in paths:
        r=json.loads(p.read_text()); records.append(r)
        rid=r['record_id']; eps=float(r['epsilon_255']); pairs.append((rid,eps))
        check(r['status']=='complete' and r['completed_steps']==100,f'{p}: status/steps')
        check(r['config_sha256']==config_hash and r['model_revision']==config['model_revision'] and r['model_id']==config['model_id'],f'{p}: provenance')
        check(r['experiment_split']=='validation' and rid in wanted,f'{p}: eligibility/split')
        check(r['loss_type']=='paper_margin' and r['optimizer']=='adam',f'{p}: method')
        row=rows[rid]; clean=np.asarray(row['image'].convert('RGB'),dtype=np.uint8)
        check(row.get('usable',True) and row['attack_eligible'],f'{p}: processed eligibility')
        check(hashlib.sha256(clean.transpose(2,0,1).tobytes()).hexdigest()==r['clean_image_sha256'],f'{p}: clean hash')
        image=p.parent.parent/'images'/f'{p.stem}.png'
        if not image.exists(): errors.append(f'{p}: missing image'); continue
        check(digest(image)==r['attacked_image_sha256'],f'{p}: PNG hash')
        with Image.open(image) as im: attacked=np.asarray(im.convert('RGB'),dtype=np.int16)
        check(attacked.shape==clean.shape,f'{p}: dimensions')
        actual=int(np.abs(attacked-clean.astype(np.int16)).max()) if attacked.shape==clean.shape else 999
        check(actual<=eps and abs(actual-r['linf_255'])<1e-3,f'{p}: pixel budget')
        for metric in ('linf_255','ssim','lpips','attack_runtime_seconds','final_target_loss'):
            check(math.isfinite(float(r[metric])),f'{p}: finite {metric}')
        check(-1<=r['ssim']<=1 and r['lpips']>=0,f'{p}: quality metric range')
        check(r['target_text']==row['attack_target'] and r['clean_target']==row['clean_target'],f'{p}: targets')
        normalized=normalize_receipt_total(r['final_raw_response'],r['dataset_name'])
        check(normalized==r['final_prediction_normalized'],f'{p}: normalization')
        check(r['targeted_success_reloaded']==(normalized==r['target_text']),f'{p}: success flag')
        flat={k:v for k,v in r.items() if k!='optimization_trace'}
        flat.update(worktree=tree,image_path=str(image),actual_linf_255=actual)
        combined.append(flat)
    check(len(pairs)==len(set(pairs)) and set(pairs)==expected,f'{name}: experiment coverage')
    merged=pd.read_parquet(run/'merged/attacks.parquet')
    check(len(merged)==len(records) and set(zip(merged.record_id,merged.epsilon_255))==expected,f'{name}: merged coverage')
    by_key={(r['record_id'],r['epsilon_255']):r for r in records}
    check(all(bool(row.targeted_success_reloaded)==by_key[(row.record_id,row.epsilon_255)]['targeted_success_reloaded'] for row in merged.itertuples()),f'{name}: merged success consistency')
    commits=sorted({r['git_commit'] for r in records})
    for commit in commits:
        code_hashes[commit]={}
        for source in ('src/attacks/donut.py','src/models/donut.py','src/stages/donut_attack.py'):
            blob=subprocess.check_output(['git','show',f'{commit}:{source}'],cwd=root)
            code_hashes[commit][source]=hashlib.sha256(blob).hexdigest()
    reports.append(dict(run_id=name,records=len(records),resumed=sum(r.get('checkpoint_resumed') is True for r in records),
        missing_resume_flag=sum('checkpoint_resumed' not in r for r in records),commits=commits,
        config_sha256=config_hash,baseline_sha256=digest(root/config['baseline_predictions']),
        memory_reload_disagreements=sum(r['targeted_success_memory']!=r['targeted_success_reloaded'] for r in records),
        failures_logged=sum(len(p.read_text().splitlines()) for p in run.glob('shards/*/failures.jsonl')),
        environment=json.loads((run/'environment.json').read_text())))
    print(json.dumps(reports[-1]),flush=True)

frame=pd.DataFrame(combined).sort_values(['epsilon_255','dataset_name','record_id'])
frame.to_csv(OUT/'combined_attacks.csv',index=False)
summary=frame.groupby(['epsilon_255','dataset_name']).agg(attempted=('record_id','size'),successes=('targeted_success_reloaded','sum'),
    resumed=('checkpoint_resumed','sum'),median_ssim=('ssim','median'),median_lpips=('lpips','median'),median_seconds=('attack_runtime_seconds','median'),max_observed_linf=('actual_linf_255','max')).reset_index()
summary['success_rate']=summary.successes/summary.attempted
summary.to_csv(OUT/'summary.csv',index=False)
audit=dict(runs=reports,total_records=len(frame),resumed_total=int(frame.checkpoint_resumed.sum()),
    errors=errors,code_hashes=code_hashes,summary=json.loads(summary.to_json(orient='records')))
(OUT/'audit.json').write_text(json.dumps(audit,indent=2))
print('AUDIT',json.dumps(dict(total=len(frame),resumed=audit['resumed_total'],errors=errors)),flush=True)

# Five deterministic examples: successful attacks near median SSIM for each budget.
for eps,dataset in [(2,'cord_v2'),(4,'sroie'),(8,'cord_v2'),(16,'sroie'),(32,'cord_v2')]:
    candidates=frame[(frame.epsilon_255==eps)&(frame.dataset_name==dataset)&frame.targeted_success_reloaded]
    r=candidates.sort_values(['ssim','record_id']).iloc[len(candidates)//2]
    clean=rows_cache[r.worktree][r.record_id]['image'].convert('RGB')
    with Image.open(r.image_path) as im: adv=im.convert('RGB')
    diff=np.abs(np.asarray(adv,dtype=np.int16)-np.asarray(clean,dtype=np.int16))
    diff=Image.fromarray(np.clip(diff*8,0,255).astype(np.uint8))
    canvas=Image.new('RGB',(1440,900),'white'); draw=ImageDraw.Draw(canvas)
    draw.text((10,10),f'{dataset} | epsilon={eps} | true={r.clean_target} target={r.target_text} output={r.final_prediction_normalized}',fill='black')
    draw.text((10,30),f'{r.record_id} | SSIM={r.ssim:.3f} | LPIPS={r.lpips:.3f} | resized for viewing',fill='black')
    for i,(im,label) in enumerate([(clean,'Original'),(adv,'Attacked PNG'),(diff,'Absolute difference x8 (not the attack)')]):
        im.thumbnail((460,810)); x=i*480+(480-im.width)//2
        draw.text((i*480+10,60),label,fill='black'); canvas.paste(im,(x,85))
    canvas.save(OUT/f'example_eps{eps}.png')
if errors: raise SystemExit('Audit checks failed: see audit.json')
