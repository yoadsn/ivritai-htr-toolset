"""Build a standalone held-out long-run comparison; no training is performed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import jepa_v3 as v3
from . import jepa_v3_eval as ev
from .jepa_scale_eval import panel_data
from .jepa_v2_gallery import png

DIRECTORY = Path('alignheb/.jepa/long')
CONTINUATION_RESULTS = Path('alignheb/jepa-scale-continuation-eval.json')
STEPS = (500, 5000, 25000)
PANEL_SEED = 731


def select(data):
    """First valid target of each of the first twelve eligible distinct windows."""
    _, _, _, records, valid, _, _, _ = data
    selected, seen = [], set()
    for row, record in enumerate(valid):
        i = records[record][0]
        if i not in seen:
            selected.append(row)
            seen.add(i)
        if len(selected) == 12:
            return selected
    raise ValueError('panel contains fewer than 12 distinct eligible windows')


def build_data(panels, seed, device, batch_size, directory=DIRECTORY):
    result = {}
    for name, data in panels.items():
        images, pages, masks, records, valid, choices, _, donors = data
        rows = select(data)
        chosen = [records[valid[row]] for row in rows]
        indices = np.array([r[0] for r in chosen])
        slots = np.array([r[1] for r in chosen])
        interpolation = ev.interpolate(images, masks, chosen)
        examples = []
        for row, record, interp in zip(rows, chosen, interpolation):
            i, slot, pos, _ = record
            y0, y1, x0, x1 = ev.patch_bounds(pos)
            candidates = []
            for j in choices[row]:
                ci, _, cp, _ = records[j]
                a, b, c, d = ev.patch_bounds(cp)
                candidates.append(png(images[ci, 0, a:b, c:d]))
            examples.append(dict(window=int(i), unit=str(pages[i]), target=int(pos),
                                 slot=int(slot), hidden=masks[i].tolist(),
                                 donor=int(donors[i]), strip=png(images[i, 0]),
                                 truth=png(images[i, 0, y0:y1, x0:x1]),
                                 interpolation=png(interp), candidates=candidates,
                                 pixel={}, jepa={}))
        result[name] = examples
        # Keep inference restricted to selected windows and their actual eval candidates.
        candidate_records = [records[j] for row in rows for j in choices[row]]
        for step in STEPS:
            for arm in ('pixel', 'jepa'):
                path = directory / f'{arm}-{seed}-{step}.pt'
                ck = torch.load(path, map_location='cpu', weights_only=True)
                model = v3.build_model().to(device).eval()
                model.load_state_dict(ck['model'])
                pred = ev.run_batches(model, 'predict', images[indices], masks[indices], device, batch_size)
                shuffled = ev.run_batches(model, 'predict', images[donors[indices]], masks[indices], device, batch_size)
                if arm == 'pixel':
                    head = nn.Linear(272, 784).to(device).eval()
                    head.load_state_dict(ck['head'])
                    with torch.inference_mode():
                        p = torch.sigmoid(head(torch.as_tensor(pred, device=device))).cpu().numpy()
                        s = torch.sigmoid(head(torch.as_tensor(shuffled, device=device))).cpu().numpy()
                    for k, ex in enumerate(examples):
                        pos = ex['target']
                        y0, y1, x0, x1 = ev.patch_bounds(pos)
                        py, px = (pos // v3.COLS) * v3.PATCH - v3.PAD_Y, (pos % v3.COLS) * v3.PATCH - v3.PAD_X
                        crop = (slice(y0-py, y1-py), slice(x0-px, x1-px))
                        ex['pixel'][str(step)] = [png(p[k, slots[k]].reshape(28, 28)[crop]),
                                                  png(s[k, slots[k]].reshape(28, 28)[crop])]
                else:
                    targets = []
                    for start in range(0, len(candidate_records), batch_size):
                        subset = candidate_records[start:start + batch_size]
                        z = ev.run_batches(model, 'encode', ev.isolated(images, subset), None, device, batch_size)
                        targets.extend(z[j, r[2]] for j, r in enumerate(subset))
                    targets = ev.unit(np.asarray(targets).reshape(len(rows), 4, -1))
                    for k, ex in enumerate(examples):
                        scores = (targets[k] * ev.unit(pred[k, slots[k]])).sum(-1)
                        shuffled_scores = (targets[k] * ev.unit(shuffled[k, slots[k]])).sum(-1)
                        ex['jepa'][str(step)] = dict(scores=scores.tolist(),
                                                    shuffled=shuffled_scores.tolist(),
                                                    accuracy=float(ev.accuracy(scores[None])[0]),
                                                    shuffled_accuracy=float(ev.accuracy(shuffled_scores[None])[0]))
                print(f'{name}: {arm} {step}', flush=True)
    return result


def continuation_models(report):
    """Return available model entries in display order, including partial runs."""
    models = report['models']
    return [(arm, str(step), entry)
            for arm in ('baseline', 'control', 'jitter')
            for step, entry in sorted(models.get(arm, {}).items(), key=lambda x: int(x[0]))]


def continuation_complete(report):
    models = report.get('models', {})
    required = {'baseline': ('0',), 'control': ('5000', '15000', '25000'),
                'jitter': ('5000', '15000', '25000')}
    return all(step in models.get(arm, {})
               and Path(models[arm][step]['checkpoint']['path']).is_file()
               and all('retrieval' in models[arm][step].get('panels', {}).get(cohort, {})
                       for cohort in ('later', 'other', 'synthetic'))
               for arm, steps in required.items() for step in steps)


def add_continuation(examples, panels, report, device, batch_size):
    """Score the exact gallery candidates with the same model as the evaluator."""
    entries = continuation_models(report)
    for arm, step, entry in entries:
        checkpoint = torch.load(entry['checkpoint']['path'], map_location='cpu', weights_only=True)
        model = v3.build_model().to(device).eval()
        model.load_state_dict(checkpoint['model'])
        key = f'{arm}:{step}'
        for name, data in panels.items():
            images, _, masks, records, valid, choices, _, donors = data
            rows = select(data)
            chosen = [records[valid[row]] for row in rows]
            indices = np.array([r[0] for r in chosen])
            slots = np.array([r[1] for r in chosen])
            pred = ev.run_batches(model, 'predict', images[indices], masks[indices], device, batch_size)
            shuffled = ev.run_batches(model, 'predict', images[donors[indices]], masks[indices], device, batch_size)
            candidate_records = [records[j] for row in rows for j in choices[row]]
            targets = []
            for start in range(0, len(candidate_records), batch_size):
                subset = candidate_records[start:start + batch_size]
                encoded = ev.run_batches(model, 'encode', ev.isolated(images, subset), None, device, batch_size)
                targets.extend(encoded[j, r[2]] for j, r in enumerate(subset))
            targets = ev.unit(np.asarray(targets).reshape(len(rows), 4, -1))
            for k, ex in enumerate(examples[name]):
                scores = (targets[k] * ev.unit(pred[k, slots[k]])).sum(-1)
                shuffled_scores = (targets[k] * ev.unit(shuffled[k, slots[k]])).sum(-1)
                ex.setdefault('continuation', {})[key] = {
                    'scores': scores.tolist(), 'shuffled': shuffled_scores.tolist(),
                    'accuracy': float(ev.accuracy(scores[None])[0]),
                    'shuffled_accuracy': float(ev.accuracy(shuffled_scores[None])[0])}
            print(f'{name}: continuation {arm} {step}', flush=True)
    return [{'key': f'{arm}:{step}', 'arm': arm, 'step': step,
             'panels': {name: panel.get('retrieval') for name, panel in entry.get('panels', {}).items()},
             'differences': {name: value['jitter_minus_control']
                             for name, value in report.get('comparisons', {}).get(step, {}).items()}
                            if arm == 'jitter' else {}}
            for arm, step, entry in entries]


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Long-run held-out gallery</title>
<style>body{font:15px system-ui;background:#f4f7f6;color:#18322d;max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.5}.panel{background:white;border:1px solid #dce7e3;border-radius:10px;padding:16px;margin:14px 0}.row{display:flex;gap:16px;flex-wrap:wrap;align-items:start}.tile{font-size:13px}.tile img{display:block;width:112px;height:112px;image-rendering:pixelated;border:1px solid #aaa}.strip{width:384px;max-width:100%;image-rendering:pixelated}select{padding:6px}table{border-collapse:collapse}td,th{padding:6px 14px 6px 0;text-align:left}small{color:#536a63}</style></head><body>
<h1>Long-run held-out gallery</h1>
<p>Fixed panels from <code>panel_data(320, 731)</code>: first 12 distinct windows with a valid four-way target in each cohort, and their first eligible target. No examples were chosen by model performance. The original three masks and cyclically shuffled donor are shared by all checkpoints.</p>
<p><strong>JEPA does not reconstruct pixels.</strong> Pixel predictions below come only from the separately trained pixel model and its sigmoid head. JEPA ranks four actual isolated target patches by cosine similarity; choice A is the true target, B–D are same-position, mean-ink-matched negatives. Ties use the v3 fractional accuracy rule. These are illustrations, not aggregate accuracy or transcription.</p>
<div class="panel"><label>Cohort <select id="cohort"></select></label> <label>Example <select id="sample"></select></label><p id="info"></p><canvas id="strip" class="strip" width="384" height="96"></canvas><p><small>Orange outlines show hidden patches; the darker outline is the selected target. Pixel values displayed as black ink on white; PNGs are quantized.</small></p></div>
<div class="panel"><h2>Selected target and pixel predictions</h2><div id="pixels" class="row"></div></div>
<div class="panel"><h2>JEPA four-way retrieval</h2><div id="choices" class="row"></div><div id="scores"></div><p><small>Each checkpoint uses its own saved model as both predictor and isolated-patch encoder. Shuffled context keeps the query mask and target, changing only the source window. The donor may share a page or writer.</small></p></div>
<div class="panel" id="continuation-panel" hidden><h2>Scale continuation: aggregate four-way retrieval</h2><p>Held-out cohort aggregates from the continuation evaluation, not the 12 illustrated examples. Baseline is the original 25k checkpoint; the other labels count additional updates. Means and 95% bootstrap intervals use equal page/writer weights. Jitter minus control is paired at the same number of updates.</p><div id="aggregate"></div><h2>Continuation scores for this example</h2><div id="continuation-scores"></div><p><small>Each saved checkpoint supplies both the predictor and the isolated-candidate encoder; A is truth. Shuffled context uses the same donor and query masks as above.</small></p></div>
<script>
const data=/* DATA */, continuation=/* CONTINUATION */, $=x=>document.getElementById(x), cohort=$('cohort'), sample=$('sample'), steps=[500,5000,25000];
Object.keys(data).forEach(n=>cohort.add(new Option(n,n)));
function setup(){sample.replaceChildren();data[cohort.value].forEach((e,i)=>sample.add(new Option(`Example ${i+1} · window ${e.window}`,i)));render()}
function tile(parent,label,src){let d=document.createElement('div');d.className='tile';let t=document.createElement('div');t.textContent=label;let im=document.createElement('img');im.src=src;im.alt=label;d.append(t,im);parent.append(d)}
function render(){let e=data[cohort.value][+sample.value];$('info').textContent=`${cohort.value} · unit ${e.unit} · window ${e.window} · shuffled donor window ${e.donor} · target ${e.slot+1} (grid position ${e.target})`;
let c=$('strip').getContext('2d'), im=new Image();im.onload=()=>{c.drawImage(im,0,0);e.hidden.forEach(p=>{let x=(p%14)*28-4,y=Math.floor(p/14)*28-8;c.fillStyle='#dce3eb';c.fillRect(x,y,28,28);c.strokeStyle=p===e.target?'#963e00':'#ed8b35';c.lineWidth=p===e.target?3:1;c.strokeRect(x+1,y+1,26,26)})};im.src=e.strip;
let p=$('pixels');p.replaceChildren();tile(p,'Ground truth',e.truth);tile(p,'Interpolation',e.interpolation);steps.forEach(s=>{tile(p,`${s} · pixel`,e.pixel[s][0]);tile(p,`${s} · shuffled pixel`,e.pixel[s][1])});
let ch=$('choices');ch.replaceChildren();e.candidates.forEach((src,i)=>tile(ch,`${'ABCD'[i]}${i===0?' · truth':''}`,src));
let table=document.createElement('table'),head=document.createElement('tr');['Step','Correct context ranking (cosine)','Shuffled context ranking (cosine)','Accuracy / shuffled'].forEach(x=>{let th=document.createElement('th');th.textContent=x;head.append(th)});table.append(head);
function rank(scores){return scores.map((v,i)=>({v,i})).sort((a,b)=>b.v-a.v||a.i-b.i).map(x=>`${'ABCD'[x.i]} ${x.v.toFixed(4)}`).join(' · ')}
steps.forEach(s=>{let d=e.jepa[s],tr=document.createElement('tr');[s,rank(d.scores),rank(d.shuffled),`${d.accuracy.toFixed(2)} / ${d.shuffled_accuracy.toFixed(2)}`].forEach(x=>{let td=document.createElement('td');td.textContent=x;tr.append(td)});table.append(tr)});$('scores').replaceChildren(table);
function makeTable(headers,rows){let t=document.createElement('table'),h=document.createElement('tr');headers.forEach(x=>{let th=document.createElement('th');th.textContent=x;h.append(th)});t.append(h);rows.forEach(row=>{let tr=document.createElement('tr');row.forEach(x=>{let td=document.createElement('td');td.textContent=x;tr.append(td)});t.append(tr)});return t}
function summary(s,unit='%'){
 if(s?.mean==null)return '—';
 const format=x=>`${(100*x).toFixed(1)}${unit}`;
 return `${format(s.mean)}${s.ci95 ? ` [${s.ci95.map(format).join(', ')}]` : ''}`;
}
$('continuation-panel').hidden=!continuation.length;
 if(continuation.length){let labels=m=>m.step==='0'?'Original 25k':`${m.arm==='jitter'?'Scale jitter':'Control'} +${Number(m.step)/1000}k`;
 $('aggregate').replaceChildren(makeTable(['Model','N','Correct','Shuffled','Blank','Interpolation','Chance','Jitter − control'],continuation.map(m=>{let r=m.panels[cohort.value],s=r?.scores||{};return [labels(m),r?.n??'—',...['model','shuffled_context','blank_context','pixel_interpolation','chance'].map(k=>summary(s[k])),summary(m.differences[cohort.value],' pp')]})));
$('continuation-scores').replaceChildren(makeTable(['Model','Correct context ranking (cosine)','Shuffled context ranking (cosine)','Accuracy / shuffled'],continuation.map(m=>{let d=e.continuation[m.key];return [labels(m),rank(d.scores),rank(d.shuffled),`${d.accuracy.toFixed(2)} / ${d.shuffled_accuracy.toFixed(2)}`]})))}}
cohort.onchange=setup;sample.onchange=render;setup();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=731, help='checkpoint seed (panel seed remains 731)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path, default=DIRECTORY / 'gallery.html')
    parser.add_argument('--continuation-results', type=Path, default=None,
                        help='include available continuation entries from this JSON (default: auto-detect complete run)')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    torch.set_num_threads(2)
    panels, _, _ = panel_data(320, PANEL_SEED)
    data = build_data(panels, args.seed, args.device, args.batch_size)
    report_path = args.continuation_results or CONTINUATION_RESULTS
    try:
        report = json.loads(report_path.read_text()) if report_path.exists() else None
    except json.JSONDecodeError:
        if args.continuation_results is not None:
            raise
        report = None
    if args.continuation_results and report is None:
        parser.error(f'continuation results not found: {report_path}')
    continuation = []
    if report is not None and (args.continuation_results is not None or continuation_complete(report)):
        continuation = add_continuation(data, panels, report, args.device, args.batch_size)
    def serialize(value):
        return json.dumps(value, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    page = HTML.replace('/* DATA */', serialize(data)).replace('/* CONTINUATION */', serialize(continuation))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
