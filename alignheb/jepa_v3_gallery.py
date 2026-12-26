"""Build the standalone trained v3 gallery: python -m alignheb.jepa_v3_gallery.

Uses saved audit records and final checkpoints only; does not train or rebuild
the cache. The historical inputs are evaluated with final, not historical,
weights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import jepa_v3 as v3
from .jepa_v2_gallery import png
from .jepa_v3_eval import patch_bounds
from .jepa_v3_train import OUTPUT, Windows

STEPS = (1, 100, 250, 400, 500)
MODES = ('ema', 'sphere', 'sphere_ema')


def audited_examples(checkpoints, windows):
    """Recover the exact five eight-window batches recorded in the checkpoints."""
    lines = {}
    for line in windows.lines:
        key = (line['page'], line['id'])
        if key in lines:
            raise ValueError(f'duplicate cached line: {key}')
        lines[key] = line
    batches = []
    for mode in MODES:
        ck = checkpoints[mode]
        config = ck['config']
        if (config['mode'] != mode or config['steps'] < max(STEPS)
                or config['batch_size'] != 8 or config['patch'] != v3.PATCH
                or config['targets'] != v3.TARGETS):
            raise ValueError(f'{mode}: checkpoint configuration is incompatible')
        selected = [a for a in ck['mask_audit'] if a['step'] in STEPS]
        selected.sort(key=lambda a: (a['step'], a['slot']))
        if [(a['step'], a['slot']) for a in selected] != [
                (step, slot) for step in STEPS for slot in range(8)]:
            raise ValueError(f'{mode}: expected exactly eight audit records per requested step')
        batches.append(selected)
    # Modes are trained with the same RNG seeds. Refuse to silently compare
    # different training inputs or masks if those runs have diverged.
    keys = ('step', 'slot', 'page', 'line', 'x', 'width', 'hidden')
    for mode, audit in zip(MODES[1:], batches[1:]):
        if any(any(a[k] != b[k] for k in keys) for a, b in zip(batches[0], audit)):
            raise ValueError(f'{mode}: audit inputs/masks differ from {MODES[0]}')
    images, examples = [], []
    for record in batches[0]:
        line = lines[(record['page'], record['line'])]
        width, x, start = line['width'], record['x'], line['offset']
        if width != record['width'] or not 0 <= x <= width - v3.WIDTH:
            raise ValueError('audit record does not match the current cache')
        image = np.array(windows.ink[start:start + v3.HEIGHT * width]
                         .reshape(v3.HEIGHT, width)[:, x:x + v3.WIDTH], copy=True)
        hidden = record['hidden']
        if len(hidden) != v3.TARGETS or len(set(hidden)) != v3.TARGETS or any(
                p < 0 or p >= v3.TOKENS for p in hidden):
            raise ValueError('invalid audited target positions')
        # Detect cache replacement or corruption, allowing float summation noise.
        if not np.isclose(image.sum(), record['window_ink'], rtol=1e-5, atol=1e-3):
            raise ValueError('audit window ink does not match the current cache')
        images.append(image)
        examples.append(dict(step=record['step'], slot=record['slot'] + 1,
                             page=str(record['page']), line=str(record['line']),
                             x=x, hidden=hidden, image=png(image)))
    return np.asarray(images, dtype=np.float32)[:, None], examples


def build_data(checkpoints, windows, device='cpu', batch_size=8):
    images, examples = audited_examples(checkpoints, windows)
    masks = np.asarray([e['hidden'] for e in examples], dtype=np.int64)
    # A cyclic shift is a strict derangement. Keep the original query mask;
    # only the source of visible pixels changes.
    donors = np.roll(np.arange(len(images)), 1)
    modes = {}
    for mode in MODES:
        checkpoint = checkpoints[mode]
        student, teacher = v3.build_model(), v3.build_model()
        student.load_state_dict(checkpoint['model'])
        teacher.load_state_dict(checkpoint['teacher'])
        student.to(device).eval()
        teacher.to(device).eval()
        full, correct, shuffled = [], [], []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                sl = slice(start, start + batch_size)
                x = torch.as_tensor(images[sl], device=device)
                h = torch.as_tensor(masks[sl], device=device)
                donor = torch.as_tensor(images[donors[sl]], device=device)
                full.append(teacher.encode(x).cpu())
                correct.append(student.predict(x, h).cpu())
                shuffled.append(student.predict(donor, h).cpu())
        full, correct, shuffled = [torch.cat(x).numpy() for x in (full, correct, shuffled)]
        def unit(x):
            return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
        full, correct, shuffled = unit(full), unit(correct), unit(shuffled)
        targets = []
        for i, hidden in enumerate(masks):
            row = []
            for slot, pos in enumerate(hidden):
                target = full[i, pos]
                similarity = full[:, pos] @ target
                order = np.argsort(-similarity, kind='stable')
                neighbours = [int(j) for j in order if j != i][:5]
                row.append(dict(correct=float(correct[i, slot] @ target),
                                shuffled=float(shuffled[i, slot] @ target),
                                similar=[dict(example=j, cosine=float(similarity[j]))
                                         for j in neighbours]))
            targets.append(row)
        modes[mode] = dict(steps=checkpoint['config']['steps'], targets=targets)
        print(f'Encoded {mode}', flush=True)
    return dict(examples=examples, modes=modes, donors=donors.tolist(),
                geometry=dict(width=v3.WIDTH, height=v3.HEIGHT, patch=v3.PATCH,
                              cols=v3.COLS, pad_x=v3.PAD_X, pad_y=v3.PAD_Y))


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JEPA v3 · trained gallery</title><style>
:root{color-scheme:light}body{font:14px system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#f3f5f8;color:#172031;line-height:1.45}h1{margin-bottom:4px}p{max-width:100ch}.bar,.panel{background:white;border:1px solid #d6dce5;border-radius:8px;padding:14px;margin:12px 0}.bar,.pair,.neighbors{display:flex;gap:16px;align-items:start;flex-wrap:wrap}select,button{padding:6px;max-width:100%}canvas{display:block;image-rendering:pixelated;border:1px solid #9ba7b4}canvas.strip{width:384px;max-width:none;cursor:pointer}.view{overflow:auto;max-width:100%}.caption{font-weight:650;margin:8px 0}.stats{color:#405066;font-size:13px}.patch{width:84px;height:84px}.neighbor{font-size:12px;max-width:120px}.active{color:#a34a00;font-weight:700}table{border-collapse:collapse}td,th{text-align:left;padding:5px 16px 5px 0}code{background:#e9edf2;padding:1px 4px}
</style></head><body>
<h1>JEPA v3 · trained gallery</h1>
<p>40 actual training windows and their three recorded masks: eight each from steps 1, 100, 250, 400 and 500. Select a window and click an orange target. Each comparison uses the <strong>final saved weights</strong> on these historical inputs, not the weights at that training step. The teacher encodes the full window; the online student predicts the three hidden features from visible patches. Sphere has no EMA teacher: its saved final online model supplies the teacher features.</p>
<p>Cosine compares each student prediction with the full-context teacher feature at that same target. The shuffled control uses another displayed training window as context, but keeps the original three target positions and compares to the original teacher feature. This is an illustrative control, not a held-out evaluation. Similar patches are the five other displayed windows whose <em>full-context teacher features at the same position</em> have the highest cosine with the selected teacher feature; they are not nearest pixels or predicted images. Target and neighbor pixels are actual cached ink, not reconstructions. PNGs are quantized for display; inference uses the float cache.</p>
<div class="bar"><label>Sample <select id="sample"></select></label><button id="prev">← Previous</button><button id="next">Next →</button><label>Mode <select id="mode"><option value="ema">EMA</option><option value="sphere">Sphere</option><option value="sphere_ema">Sphere + EMA</option></select></label><label>Target <select id="target"></select></label></div>
<p id="info"></p><div class="panel"><div class="pair" id="views"></div><p class="stats">Orange = recorded hidden target · darker orange = selected target. The 28px grid includes internal padding (8px vertical, 4px horizontal); overlays are clipped to the 96×384 image.</p></div>
<div class="panel"><h2>Feature comparison</h2><div id="scores"></div><div class="pair"><div><div class="caption">Actual selected target pixels</div><canvas id="actual" class="patch" width="28" height="28"></canvas></div><div><div class="caption">Most similar teacher features · same position</div><div class="neighbors" id="neighbors"></div></div></div></div>
<script>
const data=/* DATA */, samples=data.examples, g=data.geometry, $=id=>document.getElementById(id);
const select=$('sample'), target=$('target');
samples.forEach((e,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`Step ${e.step} · slot ${e.slot} · ${e.page} / ${e.line}`;select.append(o)});
for(let i=0;i<3;i++){let o=document.createElement('option');o.value=i;o.textContent=`Target ${i+1}`;target.append(o)}
function xy(n){return [(n%g.cols)*g.patch-g.pad_x,Math.floor(n/g.cols)*g.patch-g.pad_y]}
function image(src,fn){let im=new Image();im.onload=()=>fn(im);im.src=src}
function strip(canvas,e,masked){image(e.image,im=>{let c=canvas.getContext('2d');c.drawImage(im,0,0);e.hidden.forEach((n,i)=>{let [x,y]=xy(n);if(masked){c.fillStyle='#dce3eb';c.fillRect(x,y,g.patch,g.patch)}c.strokeStyle=i===+target.value?'#a14400':'#ef8a31';c.lineWidth=i===+target.value?3:1;c.strokeRect(x+1,y+1,g.patch-2,g.patch-2)})})}
function patch(canvas,e,pos){image(e.image,im=>{let c=canvas.getContext('2d'),[x,y]=xy(pos);c.fillStyle='white';c.fillRect(0,0,g.patch,g.patch);c.drawImage(im,-x,-y)})}
function render(){let i=+select.value,e=samples[i],slot=+target.value,pos=e.hidden[slot],mode=$('mode').value,m=data.modes[mode],t=m.targets[i][slot],donor=samples[data.donors[i]];
 $('info').textContent=`${e.page} / ${e.line} · step ${e.step}, slot ${e.slot} · x=${e.x} · target ${slot+1}: row ${Math.floor(pos/g.cols)+1}, column ${pos%g.cols+1} · final ${mode} checkpoint: ${m.steps} steps`;
 $('views').replaceChildren();for(const [title,ex,mask] of [['Teacher · full input',e,false],['Student · recorded targets hidden',e,true],['Shuffled student context · same targets',donor,true]]){let v=document.createElement('div');v.className='view';let cap=document.createElement('div');cap.className='caption';cap.textContent=title;let c=document.createElement('canvas');c.className='strip';c.width=g.width;c.height=g.height;v.append(cap,c);$('views').append(v);strip(c,{...ex,hidden:e.hidden},mask);c.onclick=event=>{let rect=c.getBoundingClientRect(),x=(event.clientX-rect.left)*g.width/rect.width,y=(event.clientY-rect.top)*g.height/rect.height;let k=e.hidden.findIndex(n=>{let [px,py]=xy(n);return x>=px&&x<px+g.patch&&y>=py&&y<py+g.patch});if(k>=0){target.value=k;render()}}}
 $('scores').textContent=`Correct context cosine: ${t.correct.toFixed(4)} · shuffled context cosine: ${t.shuffled.toFixed(4)} · difference: ${(t.correct-t.shuffled).toFixed(4)}. Donor: step ${donor.step}, slot ${donor.slot} (${donor.page} / ${donor.line}).`;
 patch($('actual'),e,pos);$('neighbors').replaceChildren();for(const n of t.similar){let d=document.createElement('div');d.className='neighbor';let c=document.createElement('canvas');c.className='patch';c.width=c.height=g.patch;let label=document.createElement('div');let other=samples[n.example];label.textContent=`${n.cosine.toFixed(4)} · step ${other.step}, slot ${other.slot}`;d.append(c,label);$('neighbors').append(d);patch(c,other,pos)}}
 select.onchange=render;target.onchange=render;$('mode').onchange=render;$('prev').onclick=()=>{select.selectedIndex=(select.selectedIndex+samples.length-1)%samples.length;render()};$('next').onclick=()=>{select.selectedIndex=(select.selectedIndex+1)%samples.length;render()};render();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output', type=Path, default=OUTPUT / 'trained.html')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    torch.set_num_threads(2)
    checkpoints = {mode: torch.load(OUTPUT / (mode + '.pt'), map_location='cpu',
                                    weights_only=True) for mode in MODES}
    data = build_data(checkpoints, Windows('train'), args.device, args.batch_size)
    page = HTML.replace('/* DATA */', json.dumps(data, separators=(',', ':'),
                         allow_nan=False).replace('</', '<\\/'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8')
    print(f'Wrote {args.output} ({len(data["examples"])} audited windows)')


if __name__ == '__main__':
    main()
