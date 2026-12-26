"""Standalone input-only v2/v3 comparison: python -m alignheb.jepa_v3_review."""
import argparse
import json
from pathlib import Path

import numpy as np

from .jepa_v2_cache import Windows
from .jepa_v2_gallery import png, replay
from .jepa_v3_data import normalize
from . import jepa_v2 as v2, jepa_v3 as v3

OUTPUT = Path(__file__).resolve().parent / '.jepa' / 'v3' / 'index.html'


def mask_stats(image, indices, patch, cols, pad_y=0, pad_x=0):
    """Report both ink-bearing targets and the fraction of window ink hidden."""
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)))
    patches = padded.reshape(padded.shape[0] // patch, patch, cols, patch).transpose(0, 2, 1, 3).reshape(-1, patch, patch)
    selected = patches[np.asarray(indices, dtype=np.int64)]
    total = float(patches.sum())
    return {'count': len(indices), 'ink_patches': int((selected.max(axis=(1, 2)) > .2).sum()),
            'ink_fraction': float(selected.sum() / total) if total else 0.0,
            'mean_ink': float(selected.mean()) if len(indices) else 0.0}


def build_data(windows):
    lines = {(line['page'], line['id']): line for line in windows.lines}
    rng = np.random.default_rng(732)
    examples, skipped = [], []
    for batch in replay(windows):
        for slot, (image, hidden, record) in enumerate(zip(batch['images'], batch['hidden'], batch['records']), 1):
            line = lines[(record['page'], record['line'])]
            width, start = line['width'], line['offset']
            strip = windows.ink[start:start + v2.HEIGHT * width].reshape(v2.HEIGHT, width)
            normalized, meta = normalize(strip, page=record['page'], line_id=record['line'])
            if normalized.shape[1] < v3.WIDTH:
                skipped.append({'step': batch['step'], 'slot': slot, **record, 'normalized_width': normalized.shape[1]})
                continue
            # Map the actual content interval, not the center of any v2 padding.
            center = (record['x'] + min(record['x'] + v2.WIDTH, width)) / 2
            x = max(0, min(normalized.shape[1] - v3.WIDTH, round(center * float(meta['scale_x']) - v3.WIDTH / 2)))
            new = np.ascontiguousarray(normalized[:, x:x + v3.WIDTH], dtype=np.float32)
            new_hidden = v3.sample_masks(new[None, None], rng)[0]
            hidden24 = v3.sample_masks(new[None, None], rng, patch=24)[0]
            old = image[0]
            examples.append({'step': batch['step'], 'slot': slot, **record, 'new_x': x,
                             'new_width': normalized.shape[1], 'scale_x': float(meta['scale_x']),
                             'baseline': float(meta['baseline']), 'body_top': float(meta['body_top']),
                             'baseline_source': str(meta['baseline_source']),
                             'old_image': png(old), 'new_image': png(new),
                              'old_hidden': hidden.tolist(), 'new_hidden': new_hidden.tolist(),
                              'new24_image': png(new), 'new24_hidden': hidden24.tolist(),
                              'old_stats': mask_stats(old, hidden, v2.PATCH, v2.COLS),
                               'new_stats': mask_stats(new, new_hidden, v3.PATCH, v3.COLS, v3.PAD_Y, v3.PAD_X),
                               'new24_stats': mask_stats(new, hidden24, 24, 16),
                             'ink': float(new.sum())})
    return {'examples': examples, 'skipped': skipped,
            'geometry': {
                'old': {'height': v2.HEIGHT, 'width': v2.WIDTH, 'patch': v2.PATCH, 'cols': v2.COLS, 'pad_y': 0, 'pad_x': 0},
                'new': {'height': v3.HEIGHT, 'width': v3.WIDTH, 'patch': v3.PATCH, 'cols': v3.COLS, 'pad_y': v3.PAD_Y, 'pad_x': v3.PAD_X},
                'new24': {'height': 96, 'width': 384, 'patch': 24, 'cols': 16, 'pad_y': 0, 'pad_x': 0}}}


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>JEPA v2 → v3 input review</title>
<style>
:root{color-scheme:light}body{font:14px system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#f3f5f8;color:#172031;line-height:1.45}h1{margin-bottom:4px}p{max-width:95ch}.bar,.panel{background:white;border:1px solid #d6dce5;border-radius:8px;padding:14px;margin:12px 0}.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap}select{max-width:100%;padding:6px}label{white-space:nowrap}.pair{display:flex;gap:20px;flex-wrap:wrap}.view{overflow:auto;max-width:100%}canvas{display:block;image-rendering:pixelated;border:1px solid #9ba7b4;width:384px;max-width:none}.caption{font-weight:650;margin:8px 0}.stats{color:#405066;font-size:13px}code{background:#e9edf2;padding:1px 4px}.legend{color:#405066}button{padding:5px 10px}#error{color:#a32a27}
</style></head><body>
<h1>JEPA v2 → v3 · input review</h1>
<p>Same replayed training-line content, two input fields. v2 uses a 192×384 window with 16px patches and its original replayed rectangular mask. v3 normalizes the <em>whole line</em>, then takes a 96×384 window centered on the corresponding content. Toggle 28px and 24px patches on the same sample. The 28px projection internally adds alignment margins of 8px top/bottom and 4px left/right, yielding a 4×14 grid; partial edge tokens contain padding and remain visible context, never targets. Overlays are clipped to the unchanged strip. The 24px grid is unpadded. Windows are not pixel-aligned across versions; horizontal centering is clamped at line edges.</p>
<p>Teacher sees the full input; student sees the target patches removed. Guess mode shows only the v3 student and hides ink statistics; uncheck it to reveal both versions. Colored outlines mark target positions, not predictions. This is an input/mask review: <strong>no trained weights, features, or predictions</strong>. PNGs quantize float ink for display. Images are shown at 1 image pixel per CSS pixel; browser zoom / device scaling can change physical pixels.</p>
<div class="bar"><label>Sample <select id="sample"></select></label><button id="prev">← Previous</button><button id="next">Next →</button><label>v3 patches <select id="patch"><option value="new">28px · internal alignment margins</option><option value="new24">24px · unpadded</option></select></label><label><input type="checkbox" id="grid"> Patch grid</label><label><input type="checkbox" id="guides" checked> v3 baseline / body top</label><label><input type="checkbox" id="targets" checked> Target outlines</label><label><input type="checkbox" id="conceal" checked> Guess mode (hide answers)</label></div>
<p id="info"></p><p class="legend">Target outline: orange · baseline: blue · body top: green. Guides use v3 normalized-image pixel coordinates; their baseline source is shown above. v2 has no corresponding guide metadata in this cache. Ruling and other non-handwriting samples remain available in the selector.</p><p id="error"></p><div id="views"></div><p id="skipped"></p>
<script>
const data = /* DATA */;
const samples=data.examples, select=document.getElementById('sample'), views=document.getElementById('views');
const initial=samples.reduce((best,e,i)=>e.ink>(samples[best]?.ink??-1)?i:best,0);
samples.forEach((e,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`Step ${e.step} · slot ${e.slot} · ${e.page} / ${e.line}`;select.append(o)});
select.value=initial;
function stats(s){return `${s.count} targets · ${s.ink_patches}/${s.count} with max ink > 0.2 · ${(100*s.ink_fraction).toFixed(1)}% of window ink hidden · target mean ink ${s.mean_ink.toFixed(3)}`}
function draw(canvas,src,hidden,patch,cols,student,guide,padX,padY){
 const ctx=canvas.getContext('2d'),img=new Image(); img.onload=()=>{ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0);
 if(student){ctx.fillStyle='#dce3eb';for(const n of hidden)ctx.fillRect((n%cols)*patch-padX,Math.floor(n/cols)*patch-padY,patch,patch)}
 if(document.getElementById('grid').checked){ctx.strokeStyle='rgba(30,50,75,.28)';ctx.lineWidth=1;ctx.beginPath();for(let x=-padX;x<=canvas.width;x+=patch){ctx.moveTo(x+.5,0);ctx.lineTo(x+.5,canvas.height)}for(let y=-padY;y<=canvas.height;y+=patch){ctx.moveTo(0,y+.5);ctx.lineTo(canvas.width,y+.5)}ctx.stroke()}
 if(document.getElementById('targets').checked){ctx.strokeStyle='#e16c13';ctx.lineWidth=1;for(const n of hidden)ctx.strokeRect((n%cols)*patch-padX+.5,Math.floor(n/cols)*patch-padY+.5,patch-1,patch-1)}
 if(guide && document.getElementById('guides').checked){for(const [y,color] of [[guide.baseline,'#1667d9'],[guide.body_top,'#15915c']]){ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(0,y+.5);ctx.lineTo(canvas.width,y+.5);ctx.stroke()}}};img.src=src;
}
function render(){const e=samples[+select.value];if(!e){document.getElementById('error').textContent='No replayed lines had a normalized width of at least 384 pixels.';return}document.getElementById('info').textContent=`${e.page} / ${e.line} · step ${e.step}, slot ${e.slot} · v2 x=${e.x} / ${e.width}px · v3 x=${e.new_x} / ${e.new_width}px · horizontal scale ${e.scale_x.toFixed(3)} · baseline source: ${e.baseline_source}`;views.replaceChildren();
 const conceal=document.getElementById('conceal').checked;
 const selected=document.getElementById('patch').value;
 for(const version of (conceal?[selected]:['old',selected])){const old=version==='old',geo=data.geometry[version],panel=document.createElement('section');panel.className='panel';const title=document.createElement('h2');title.textContent=`${old?'v2':'v3'} · ${geo.height} × ${geo.width} · ${geo.patch}px patches`;panel.append(title);if(!conceal){const stat=document.createElement('p');stat.className='stats';stat.textContent=stats(e[version+'_stats']);panel.append(stat)}const pair=document.createElement('div');pair.className='pair';panel.append(pair);views.append(panel);for(const student of (conceal?[true]:[false,true])){const view=document.createElement('div');view.className='view';const cap=document.createElement('div');cap.className='caption';cap.textContent=student?'Student · targets hidden':'Teacher · full input';view.append(cap);const canvas=document.createElement('canvas');canvas.width=geo.width;canvas.height=geo.height;view.append(canvas);pair.append(view);draw(canvas,e[version+'_image'],e[version+'_hidden'],geo.patch,geo.cols,student,old?null:e,geo.pad_x,geo.pad_y)}}}
 select.onchange=render;for(const id of ['patch','grid','guides','targets','conceal'])document.getElementById(id).onchange=render;document.getElementById('prev').onclick=()=>{select.selectedIndex=(select.selectedIndex-1+samples.length)%samples.length;render()};document.getElementById('next').onclick=()=>{select.selectedIndex=(select.selectedIndex+1)%samples.length;render()};document.getElementById('skipped').textContent=`${samples.length} available of 40 replayed windows; ${data.skipped.length} skipped because their normalized whole line was shorter than ${data.geometry.new.width}px (no padding).`;
render();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    data = build_data(Windows('train'))
    page = HTML.replace('/* DATA */', json.dumps(data, separators=(',', ':'), allow_nan=False).replace('</', '<\\/'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8')
    print(f"Wrote {args.output}: {len(data['examples'])} windows, {len(data['skipped'])} too short")


if __name__ == '__main__':
    main()
