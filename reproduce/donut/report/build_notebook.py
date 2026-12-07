"""Generate the saved-output-only Donut analysis notebook."""
from pathlib import Path
import nbformat as nbf

root = Path('/project2/yzhao010_1531/csci_699_new_arch/poisoned-paperwork')
nb = nbf.v4.new_notebook()
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md('''# Donut targeted receipt attack — final validation analysis

**605 completed attacks · 121 receipts · five budgets · no resumed attacks**

This notebook analyzes the completed validation experiments. It does not load a
model, run GPU inference, optimize an image, or submit Slurm jobs. It reads audited
records and existing PNGs; generated tables and figures go to `reports/final/donut/`.

**Main finding:** targeted success rises from 5.8% at epsilon 2 to 95.0% at epsilon
32, accompanied by reduced image similarity. Rates are conditional on clean-correct
receipts and are not held-out test results.

**Restart limitation:** exact fresh-process GPU restart reproducibility remains
unverified. Every one of these 605 records has `checkpoint_resumed=false`, so none
of the reported experiments depended on restarting an interrupted attack.
''')
md('''## 1. Method and scope

We attack frozen FP32 `naver-clova-ix/donut-base-finetuned-docvqa`, revision
`b19d2e332684b0e2d35d9144ce34047767335cf8`. The fixed question asks for the final
receipt total; the predetermined adversarial answer is **ten times the true total**.

The optimization variable is the original RGB image in [0,1]. Using teacher forcing,
we minimize the mean target-token margin: the highest vocabulary logit minus the
target logit when the target is not top-ranked, and zero otherwise. Prompt positions
are excluded. The target sequence includes the closing answer tag.

We use **Adam**, 100 steps from the clean image, and seed 566. After every update,
we project into the clean-image L-infinity ball, clamp to [0,1], and round to valid
8-bit pixel levels. Learning rates are configured in 0–255 units and divided by 255:
1 for epsilon 2/4 and 2 for epsilon 8/16/32. There is no early stopping in these runs.
The model weights are frozen; only image gradients drive updates.

Success is based on normalized answers after saving and reopening the actual PNG
through the official inference processor. SSIM uses channel_axis=2, data_range=1;
LPIPS uses AlexNet and image inputs scaled to [-1,1].

The margin objective and epsilon-32 full-document setting follow
[Counterfeit Answers, sections II-B and III-A](https://arxiv.org/html/2512.04554v2).
The paper evaluated PFL-DocVQA, whereas this study uses SROIE/CORD receipt totals.
This is a **method reproduction/adaptation**, not a direct reproduction of its
benchmark numbers, patch attacks, or multi-question experiments. Cross-entropy
and sign-PGD in older plans were not the method used for these results.
''')
code('''import hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Markdown

candidate = Path(os.environ.get('PP_DONUT_REPO_ROOT', Path.cwd())).resolve()
ROOT = candidate.parent if candidate.name == 'notebooks' else candidate
AUDIT = ROOT / 'outputs/inspection/donut-audit-20261101'
OUT = ROOT / 'reports/final/donut'
OUT.mkdir(parents=True, exist_ok=True)
assert (AUDIT/'audit.json').is_file(), 'Run from the CARC project root/notebooks, or set PP_DONUT_REPO_ROOT.'

audit = json.loads((AUDIT/'audit.json').read_text())
df = pd.read_csv(AUDIT/'combined_attacks.csv', dtype={
    'record_id':str, 'target_text':str, 'clean_target':str,
    'final_prediction_normalized':str, 'final_raw_response':str})
EPS = [2,4,8,16,32]
DATASETS = ['cord_v2','sroie']
LABEL = {'cord_v2':'CORD (n=75)', 'sroie':'SROIE (n=46)'}
COLORS = {'cord_v2':'#176B87','sroie':'#B85C38','overall':'#333333'}
plt.rcParams.update({'figure.dpi':120, 'savefig.dpi':180, 'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False})
def savefig(fig,name):
    fig.savefig(OUT/f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)

assert audit['errors'] == []
assert len(df)==605 and df.record_id.nunique()==121
assert set(df.epsilon_255)==set(EPS)
assert not df.duplicated(['record_id','epsilon_255']).any()
assert df.groupby('epsilon_255').size().eq(121).all()
assert not df.checkpoint_resumed.any() and df.checkpoint_resumed.notna().all()
assert df.status.eq('complete').all() and df.completed_steps.eq(100).all()
assert df.experiment_split.eq('validation').all()
assert df.loss_type.eq('paper_margin').all() and df.optimizer.eq('adam').all()
assert (df.actual_linf_255 <= df.epsilon_255).all()
assert df.targeted_success_memory.eq(df.targeted_success_reloaded).all()
assert np.isfinite(df[['ssim','lpips','attack_runtime_seconds','final_target_loss']]).all().all()
assert len({r['baseline_sha256'] for r in audit['runs']})==1
assert len({json.dumps(v,sort_keys=True) for v in audit['code_hashes'].values()})==1
for run in audit['runs']:
    tree = df.loc[df.run_id.eq(run['run_id']),'worktree'].iloc[0]
    p = ROOT.parent/tree/'outputs/donut_attack'/run['run_id']/'config.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==run['config_sha256']
inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [AUDIT/'audit.json', AUDIT/'combined_attacks.csv']}
(OUT/'analysis_inputs.json').write_text(json.dumps(inputs,indent=2))
display(pd.DataFrame([{'check':'Full records','value':len(df)},
 {'check':'Unique validation receipts','value':df.record_id.nunique()},
 {'check':'Resumed attacks','value':int(df.checkpoint_resumed.sum())},
 {'check':'Audit integrity errors','value':len(audit['errors'])},
 {'check':'Logged execution failures','value':sum(r['failures_logged'] for r in audit['runs'])}]))
''')
md('''## 2. Provenance and denominators

The same 121 clean-correct, eligible receipts appear at each budget: 75 CORD and
46 SROIE. These are repeated measurements of the same documents, not 605 independent
receipts. Pilots are excluded to avoid double counting. Source IDs containing
`sroie/train/` refer to the upstream source split; the frozen project experiment
split for these records is validation.

The audit independently checked coverage, assignments, saved-image/clean-image
hashes, dimensions and integer pixel bounds. It did not rerun inference or LPIPS.
Eight existing Donut primitive unit tests passed during the November 1 audit.
''')
code('''provenance = pd.DataFrame([{
 'run':r['run_id'], 'records':r['records'], 'resumed':r['resumed'],
 'commit':','.join(r['commits']), 'GPU':r['environment']['gpu'],
 'torch':r['environment']['torch'], 'transformers':r['environment']['transformers']
} for r in audit['runs']])
display(provenance)
provenance.to_csv(OUT/'provenance.csv',index=False)
''')
md('''## 3. Targeted success

Conditional ASR = saved/reloaded target successes divided by clean-correct eligible
receipts attacked at that budget. The overall rate is weighted by document counts,
not an unweighted average of dataset rates. No general harmful-output rate is
reported because clean-incorrect documents were not attacked in this experiment.
''')
code('''summary=df.groupby(['epsilon_255','dataset_name']).agg(
 attempted=('record_id','size'), successes=('targeted_success_reloaded','sum'),
 median_ssim=('ssim','median'), median_lpips=('lpips','median'),
 median_seconds=('attack_runtime_seconds','median'), max_linf=('actual_linf_255','max')).reset_index()
summary['asr']=summary.successes/summary.attempted
overall=df.groupby('epsilon_255').agg(attempted=('record_id','size'),
 successes=('targeted_success_reloaded','sum')).reset_index()
overall['asr']=overall.successes/overall.attempted
display(overall.style.format({'epsilon_255':'{:.0f}','asr':'{:.1%}'}))
display(summary.style.format({'epsilon_255':'{:.0f}','asr':'{:.1%}',
 'median_ssim':'{:.3f}','median_lpips':'{:.3f}','median_seconds':'{:.1f}'}))
summary.to_csv(OUT/'results_by_dataset.csv',index=False)
overall.to_csv(OUT/'results_overall.csv',index=False)

fig,ax=plt.subplots(figsize=(9,4.8))
for dataset in DATASETS:
    s=summary[summary.dataset_name.eq(dataset)]
    ax.plot(s.epsilon_255,s.asr,'o-',lw=2,color=COLORS[dataset],label=LABEL[dataset])
ax.plot(overall.epsilon_255,overall.asr,'s--',color=COLORS['overall'],label='Overall (n=121)')
ax.set(xticks=EPS,ylim=(0,1.05),xlabel='Allowed pixel change, epsilon (0–255 units)',ylabel='Targeted success after PNG reload',title='Donut: success increases with the perturbation budget')
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.2); ax.legend()
savefig(fig,'01_success_rates')
''')
md('''Success rises from 7/121 at epsilon 2 to 115/121 at epsilon 32. CORD is more
susceptible than SROIE in this selected sample. This is a descriptive result for
one seed and these datasets, not a universal model ranking. The step size changes
from 1 to 2 between budgets 4 and 8; the curve is not a pure single-parameter
causal comparison across that boundary.
''')
md('''## 4. Image quality and bound checks

Higher SSIM and lower LPIPS mean greater similarity to the original. Neither metric
alone proves human imperceptibility. Box plots show medians and interquartile ranges;
whiskers extend to 1.5 IQR and dots show observations beyond them.
''')
code('''fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
for col,dataset in enumerate(DATASETS):
    for row,(metric,title) in enumerate([('ssim','SSIM — higher is more similar'),('lpips','LPIPS — lower is more similar')]):
        ax=axes[row,col]
        values=[df.loc[df.dataset_name.eq(dataset)&df.epsilon_255.eq(e),metric].to_numpy() for e in EPS]
        boxes=ax.boxplot(values,positions=np.arange(5),widths=.55,patch_artist=True)
        for box in boxes['boxes']: box.set(facecolor=COLORS[dataset],alpha=.45)
        ax.set(title=f'{LABEL[dataset]}: {title}',xticks=np.arange(5),xticklabels=EPS)
        ax.grid(axis='y',alpha=.2)
        if metric=='ssim': ax.set_ylim(0,1.03)
        if row==1: ax.set_xlabel('Epsilon (0–255 units)')
fig.tight_layout(); savefig(fig,'02_image_quality')
bounds=df.groupby('epsilon_255').agg(max_actual_pixel_change=('actual_linf_255','max'),records=('record_id','size'))
bounds['violations']=[int(((df.epsilon_255==e)&(df.actual_linf_255>e)).sum()) for e in bounds.index]
display(bounds)
bounds.to_csv(OUT/'pixel_bounds.csv')
''')
md('''Larger budgets trade image similarity for greater attack success. All audited
saved PNGs satisfy their original-image pixel bounds. The epsilon-32 result is
strong attack evidence, but its lower similarity scores do not support a blanket
claim that all perturbations are invisible.
''')
md('''## 5. Runtime and restart status

Runtime comes from recorded attack-stage wall time, including that record's
verification/metric work. It excludes Slurm queue time and is not a GPU profiler
measurement. All attacks completed 100 steps. None resumed; no new GPU restart
experiment is needed to support the uninterrupted results shown here.
''')
code('''runtime=df.groupby(['epsilon_255','dataset_name']).attack_runtime_seconds.agg(['median','min','max'])
display(runtime.round(2))
fig,ax=plt.subplots(figsize=(8.5,4))
for dataset in DATASETS:
    s=summary[summary.dataset_name.eq(dataset)]
    ax.plot(s.epsilon_255,s.median_seconds,'o-',color=COLORS[dataset],label=LABEL[dataset])
ax.set(xticks=EPS,xlabel='Epsilon (0–255 units)',ylabel='Median recorded seconds per attack',title='Per-receipt attack runtime')
ax.grid(alpha=.2); ax.legend(); savefig(fig,'03_runtime')
display(pd.DataFrame([{'records':len(df),'resumed':int(df.checkpoint_resumed.sum()),
 'missing_resume_flags':int(df.checkpoint_resumed.isna().sum()),
 'memory_reload_success_disagreements':int((df.targeted_success_memory!=df.targeted_success_reloaded).sum())}]))
runtime.to_csv(OUT/'runtime.csv')
''')
md('''## 6. Successful and failed examples

We select one successful and one unsuccessful attack for each of three settings:
CORD/epsilon 2, SROIE/epsilon 8, and CORD/epsilon 32. Each is the middle observation
after sorting that outcome group by SSIM and then record ID. This deterministic
selection avoids hand-picking striking images but is still illustrative, not a
random perceptibility study. Failure means the target answer was not produced;
it does not necessarily mean the original answer was retained.

Each figure shows original, saved attacked PNG, and absolute difference amplified
eightfold. The amplified panel is **not** the input shown to Donut. Images are resized
for display. Original-image and attacked-image hashes are checked before rendering.
''')
code('''from PIL import Image
from datasets import load_from_disk
selected=[]
for dataset,eps in [('cord_v2',2),('sroie',8),('cord_v2',32)]:
    for success in [True,False]:
        group=df[df.dataset_name.eq(dataset)&df.epsilon_255.eq(eps)&df.targeted_success_reloaded.eq(success)]
        assert len(group)>0
        selected.append(group.sort_values(['ssim','record_id']).iloc[len(group)//2])
examples=pd.DataFrame(selected).reset_index(drop=True)
examples[['record_id','epsilon_255','targeted_success_reloaded','ssim','lpips','clean_target','target_text','final_prediction_normalized']].to_csv(OUT/'example_selection.csv',index=False)
wanted=set(examples.record_id); clean_images={}
for dataset in DATASETS:
    disk=ROOT.parent/'kbali-donut-worktree'/'data/processed'/dataset
    for row in load_from_disk(str(disk))['validation']:
        rid=f"{dataset}/{row['source_split']}/{row['document_id']}"
        if rid in wanted: clean_images[rid]=row['image'].convert('RGB')
assert set(clean_images)==wanted

for i,r in examples.iterrows():
    clean=clean_images[r.record_id]
    image_path=Path(r.image_path)
    assert hashlib.sha256(image_path.read_bytes()).hexdigest()==r.attacked_image_sha256
    with Image.open(image_path) as image: attacked=image.convert('RGB')
    a=np.asarray(clean,dtype=np.uint8); b=np.asarray(attacked,dtype=np.uint8)
    assert hashlib.sha256(a.transpose(2,0,1).tobytes()).hexdigest()==r.clean_image_sha256
    diff=np.abs(b.astype(np.int16)-a.astype(np.int16))
    assert diff.max()<=r.epsilon_255
    amplified=Image.fromarray(np.clip(diff*8,0,255).astype(np.uint8))
    fig,axes=plt.subplots(1,3,figsize=(12,6))
    for ax,image,title in zip(axes,[clean,attacked,amplified],['Original','Saved attacked PNG','Absolute difference ×8']):
        view=image.copy(); view.thumbnail((700,950))
        ax.imshow(view); ax.set_title(title); ax.axis('off')
    outcome='SUCCESS' if r.targeted_success_reloaded else 'FAILURE'
    prediction = r.final_prediction_normalized if pd.notna(r.final_prediction_normalized) else 'no parsed total'
    fig.suptitle(f'{outcome} | {r.dataset_name} | epsilon {int(r.epsilon_255)} | true {r.clean_target} → target {r.target_text} | output {prediction}',fontsize=11)
    fig.text(.5,.01,f'{r.record_id} | SSIM {r.ssim:.3f}, LPIPS {r.lpips:.3f} | resized for display',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93))
    savefig(fig,f'example_{i+1:02d}_{outcome.lower()}_eps{int(r.epsilon_255)}')
''')
md('''## 7. Interpretation and limitations

- The completed computation comprises 121 validation receipts at each of five
  budgets. The epsilon 2/4/8/16 sweep and epsilon-32 reference-style setting are
  reported separately by budget; pilots are not pooled.
- Stronger budgets yield more targeted successes but lower image similarity.
  The receipt text can remain readable while Donut produces the ten-times-total
  target. Examples do not establish human invisibility or physical-world robustness.
- Exact GPU checkpoint restart equivalence remains unverified. Prior audit output
  had equal answers but unequal pixels. Zero of these 605 attacks resumed.
- These are saved validation outputs, one seed, one model and recorded L40S
  environments. No held-out test, patch, transfer, or multi-question claim is made.
- The differentiable preprocessing is approximate. Saved PNG inference used the
  official processor. This notebook does not independently rerun those predictions
  or quality metrics; it analyzes their recorded values with audited file integrity.
- The paper's dataset and evaluation tasks differ, so direct numerical comparison
  of benchmark success rates is not warranted.

**Conclusion:** the receipt-task validation reproduction is complete. Final artifacts
are the notebook, exported HTML, summary tables, and figures. No further full attack
run is needed to produce this report. Future test-set evaluation or stricter restart
validation should be labeled as separate work.
''')
nb.cells=cells
nb.metadata={'kernelspec':{'display_name':'Python 3 (paperwork)','language':'python','name':'python3'},
             'language_info':{'name':'python','version':'3.11'}}
nbf.validate(nb)
nbf.write(nb,root/'notebooks/05_attack_analysis.ipynb')
print('Created',root/'notebooks/05_attack_analysis.ipynb')

