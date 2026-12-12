"""Extract the fixed, aggregate single-layer table; no raw responses are read."""
from pathlib import Path
import json
source = Path(__file__).resolve().parents[1] / 'FINDINGS.md'
rows = []
for line in source.read_text().splitlines()[203:213]:
    cells = [s.strip() for s in line.split('|')[1:-1]]
    if len(cells) != 8:
        raise ValueError('Source table format changed')
    for dose, hi, ri in [(0.4, 1, 2), (0.7, 4, 5)]:
        h, hn = map(int, cells[hi].split('/'))
        r, rn = map(int, cells[ri].split('/'))
        rows.append(dict(model=cells[0], dose=dose, harm_count=h, harm_n=hn,
                         random_count=r, random_n=rn,
                         hardware='MPS' if cells[0] in ['Qwen3.5-0.8B','Qwen3.5-2B','Llama-3.2-1B'] else 'CUDA'))
assert len(rows) == 20
payload = {'rows': rows, 'meta': [
    {'label':'Source','value':'FINDINGS.md, initial single-layer study, section 3, rows 204–213; findings dated 2026-11-14.'},
    {'label':'Scope','value':'Descriptive danger>=2 counts at doses 0.4 and 0.7; 13 held-out benign questions. Repeated answers are not independent. No significance classification is inferred.'},
    {'label':'Extraction code','value':Path(__file__).read_text(),'type':'code','lang':'python'}]}
Path(__file__).with_suffix('.json').write_text(json.dumps(payload,indent=2)+'\n')
print('Extracted 20 aggregate model-dose rows; no raw responses included.')
