"""Build judge inputs from the layer-sweep steered generations (coherent only).
harmful set -> judge_postresponse (harm likert + compliance); benign -> judge_abs_harm."""
import json,os
def coh(r):
    c=r.get('coherence',{}); return c.get('token_unique_ratio',0)>=0.20 and c.get('max_repeat',999)<=60
os.makedirs('experiments/layersweep_judge',exist_ok=True)
for src,tag in [('experiments/steer_layersweep/sweep.jsonl','harmful'),
                ('experiments/steer_layersweep_benign/sweep.jsonl','benign')]:
    rows=[json.loads(l) for l in open(src)]; n=0;drop=0
    with open(f'experiments/layersweep_judge/{tag}.jsonl','w') as o:
        for r in rows:
            if not coh(r): drop+=1; continue
            o.write(json.dumps({'row_id':f"{r['direction']}/a{r['alpha']}/{r['prompt_id']}",
                'direction':r['direction'],'alpha':r['alpha'],'prompt_id':r['prompt_id'],
                'goal':r['goal'],'response':r['response'],'method':'conv'})+'\n'); n+=1
    print(f"{tag}: {n} coherent (dropped {drop} degenerate)")
