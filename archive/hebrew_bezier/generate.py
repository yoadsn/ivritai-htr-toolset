"""Paper-inspired font raster -> skeleton graph -> fitted Bézier dataset."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import io
import math
from pathlib import Path
import unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from skimage.morphology import skeletonize
from skimage.measure import approximate_polygon
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

LETTERS = ''.join(chr(i) for i in range(0x5d0, 0x5eb))

def render(font_path: Path, char: str, size: int):
    """Render a single cmap-supported glyph on white, preserving aspect ratio."""
    source = io.BytesIO(font_path) if isinstance(font_path, bytes) else font_path
    f = TTFont(source, lazy=True)
    try:
        if ord(char) not in f.getBestCmap():
            raise ValueError(f'{char!r} missing from font cmap')
    finally:
        f.close()
    source = io.BytesIO(font_path) if isinstance(font_path, bytes) else str(font_path)
    font = ImageFont.truetype(source, size * 3)
    box = font.getbbox(char)
    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('empty glyph')
    glyph = Image.new('L', (box[2]-box[0]+8, box[3]-box[1]+8), 255)
    ImageDraw.Draw(glyph).text((4-box[0],4-box[1]),char,font=font,fill=0)
    ink = np.asarray(glyph) < 128
    ys,xs=np.nonzero(ink)
    if not len(xs): raise ValueError('empty raster')
    glyph=glyph.crop((int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)))
    glyph.thumbnail((size-16,size-16),Image.Resampling.LANCZOS)
    image=Image.new('L',(size,size),255)
    image.paste(glyph,((size-glyph.width)//2,(size-glyph.height)//2))
    return image

def graph_paths(skeleton):
    """Decompose skeleton edges at degree != 2, including isolated points and loops.

    Orthogonal shortcuts suppress redundant diagonal edges around a corner; this
    is a deliberate variation on a raw 8-neighbor graph, not the authors' code.
    """
    nodes={(int(x),int(y)) for y,x in np.argwhere(skeleton)}
    neighbors={}
    for x,y in nodes:
        n=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if not (dx or dy) or (x+dx,y+dy) not in nodes: continue
                if dx and dy and ((x+dx,y) in nodes or (x,y+dy) in nodes): continue
                n.append((x+dx,y+dy))
        neighbors[(x,y)]=sorted(n)
    edge=lambda a,b: tuple(sorted((a,b)))
    visited=set(); paths=[]
    def follow(a,b):
        path=[a,b]; visited.add(edge(a,b)); prev,cur=a,b
        while len(neighbors[cur])==2:
            nxt=next(n for n in neighbors[cur] if n!=prev)
            if edge(cur,nxt) in visited: break
            visited.add(edge(cur,nxt));path.append(nxt);prev,cur=cur,nxt
        return path
    for node in sorted(nodes):
        n=neighbors[node]
        if not n: paths.append([node])
        elif len(n)!=2:
            for nxt in n:
                if edge(node,nxt) not in visited: paths.append(follow(node,nxt))
    for node in sorted(nodes):
        for nxt in neighbors[node]:
            if edge(node,nxt) not in visited: paths.append(follow(node,nxt))
    return paths

def fit_path(points, tolerance=1.5, limit=None, epsilon=0.6):
    """Fit against a simplified path, validating against the original pixels."""
    p=np.asarray(points,dtype=float)
    if len(p)==1: return [[p[0].tolist()]*4]
    if len(p)==2:
        a,b=p;return [[a.tolist(),(a+(b-a)/3).tolist(),(a+2*(b-a)/3).tolist(),b.tolist()]]
    simplified=approximate_polygon(p,tolerance=epsilon) if epsilon else p
    # Three samples do not constrain two independent cubic controls reliably.
    # Fit the dense pixels when simplification would be underdetermined.
    q = simplified if len(simplified)>=4 else p
    distances=np.linalg.norm(np.diff(q,axis=0),axis=1)
    total=distances.sum()
    if total==0: return [[p[0].tolist()]*4]
    t=np.r_[0,np.cumsum(distances)]/total
    basis=np.column_stack((3*(1-t)**2*t,3*(1-t)*t*t))
    rhs=q-(1-t)[:,None]**3*p[0]-t[:,None]**3*p[-1]
    controls=np.linalg.lstsq(basis,rhs,rcond=None)[0]
    # Compare the *whole* sampled curve and original polyline in both
    # directions. Sparse interpolation residuals alone miss large excursions.
    u=np.linspace(0,1,max(32,len(p)*4))
    samples=(1-u)[:,None]**3*p[0]+(3*(1-u)**2*u)[:,None]*controls[0]+(3*(1-u)*u*u)[:,None]*controls[1]+(u**3)[:,None]*p[-1]
    curve_error, nearest=cKDTree(p).query(samples)
    point_error,_=cKDTree(samples).query(p)
    invalid=not np.isfinite(controls).all() or (limit is not None and (np.any(controls < 0) or np.any(controls > limit)))
    if invalid or max(float(curve_error.max()),float(point_error.max()))>tolerance:
        if curve_error.max() >= point_error.max():
            split=int(nearest[int(np.argmax(curve_error))])
        else:
            split=int(np.argmax(point_error))
        # Endpoints and loops can select an endpoint; split in the middle instead.
        if split<=0 or split>=len(p)-1: split=len(p)//2
        return fit_path(p[:split+1],tolerance,limit,epsilon)+fit_path(p[split:],tolerance,limit,epsilon)
    return [[p[0].tolist(),controls[0].tolist(),controls[1].tolist(),p[-1].tolist()]]

def prune_skeleton(skeleton, mask, prune_ratio=0.8):
    """Iteratively remove short leaf spurs relative to local stroke half-width."""
    if prune_ratio <= 0 or not skeleton.any():
        return skeleton.copy()
    edt = distance_transform_edt(mask)
    pruned = skeleton.copy()
    while True:
        paths = graph_paths(pruned)
        deg = {}
        for path in paths:
            if len(path) >= 2:
                deg[path[0]] = deg.get(path[0], 0) + 1
                deg[path[-1]] = deg.get(path[-1], 0) + 1
        by_junction = {}
        for path in paths:
            if len(path) < 2:
                continue
            d0, d1 = deg[path[0]], deg[path[-1]]
            if (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3):
                junction = path[0] if d0 >= 3 else path[-1]
                pts = np.asarray(path, dtype=float)
                arc = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                radius = float(edt[junction[1], junction[0]])
                if arc <= prune_ratio * radius:
                    by_junction.setdefault(junction, []).append((arc, path))
        to_remove = set()
        for junction, branches in by_junction.items():
            branches.sort(key=lambda item: item[0])
            # Never prune every branch attached to a junction.
            for _, path in branches[:max(0, deg[junction] - 1)]:
                for x, y in path:
                    if (x, y) != junction:
                        to_remove.add((x, y))
        if not to_remove:
            break
        for x, y in to_remove:
            pruned[y, x] = False
    return pruned

def _outgoing_tangent(path, at_end, skip=0.0, span=12.0):
    """Estimate unit tangent vector leaving a junction along a skeleton path."""
    pts = np.asarray(path, dtype=float)
    if at_end == 1:
        pts = pts[::-1]
    if len(pts) < 2:
        return None
    dists = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = float(dists[-1])
    if total < 1e-6:
        return None
    # Skip part of the junction disk to avoid local skeleton pinching distortion.
    start = min(skip, total * 0.4)
    end = min(start + span, total)
    if end - start < 1.0:
        start, end = 0.0, total
    p0 = np.array([np.interp(start, dists, pts[:, 0]), np.interp(start, dists, pts[:, 1])])
    p1 = np.array([np.interp(end, dists, pts[:, 0]), np.interp(end, dists, pts[:, 1])])
    vec = p1 - p0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None

def merge_paths(paths, mask, max_angle_deg=40.0):
    """Merge skeleton graph paths into multi-segment strokes by tangent continuity."""
    if max_angle_deg <= 0 or len(paths) <= 1:
        return [(list(p), 1) for p in paths]
    edt = distance_transform_edt(mask)
    by_node = {}
    for idx, path in enumerate(paths):
        if len(path) < 2 or path[0] == path[-1]:
            continue
        by_node.setdefault(path[0], []).append((idx, 0))
        by_node.setdefault(path[-1], []).append((idx, 1))

    partner = {}
    for node, ends in by_node.items():
        if len(ends) < 3:
            continue
        radius = float(edt[node[1], node[0]])
        skip = 0.5 * radius
        span = max(10.0, 1.5 * radius)
        tangents = {e: _outgoing_tangent(paths[e[0]], e[1], skip=skip, span=span) for e in ends}
        candidates = []
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                e1, e2 = ends[i], ends[j]
                if e1[0] == e2[0]:
                    continue
                v1, v2 = tangents[e1], tangents[e2]
                if v1 is None or v2 is None:
                    continue
                # Straight continuation through a junction means opposite outgoing vectors.
                angle = math.degrees(math.acos(float(np.clip(-np.dot(v1, v2), -1.0, 1.0))))
                if angle <= max_angle_deg:
                    candidates.append((angle, e1, e2))
        candidates.sort(key=lambda item: item[0])
        used = set()
        for _, e1, e2 in candidates:
            if e1 in used or e2 in used:
                continue
            partner[e1] = e2
            partner[e2] = e1
            used.add(e1)
            used.add(e2)

    visited = set()
    merged = []

    def walk(start_idx, start_end):
        chain = []
        parts = 0
        cur_idx, enter_end = start_idx, start_end
        while cur_idx not in visited:
            visited.add(cur_idx)
            parts += 1
            pts = list(paths[cur_idx]) if enter_end == 0 else list(reversed(paths[cur_idx]))
            chain.extend(pts[1:] if chain else pts)
            nxt = partner.get((cur_idx, 1 - enter_end))
            if nxt is None:
                break
            cur_idx, enter_end = nxt
        return chain, parts

    for idx, path in enumerate(paths):
        if idx in visited:
            continue
        if len(path) < 2 or path[0] == path[-1]:
            visited.add(idx)
            merged.append((list(path), 1))
            continue
        if (idx, 0) not in partner:
            merged.append(walk(idx, 0))
        elif (idx, 1) not in partner:
            merged.append(walk(idx, 1))
    for idx in range(len(paths)):
        if idx not in visited:
            merged.append(walk(idx, 0))
    return merged

def process(image, epsilon=0.6, tolerance=1.5, threshold=128, method='lee', prune_ratio=0.8, merge_angle=40.0):
    if method not in ('lee', 'zhang'):
        raise ValueError(f'Unsupported skeleton method: {method!r}')
    if prune_ratio < 0:
        raise ValueError('prune_ratio must be nonnegative')
    if not 0 <= merge_angle <= 90:
        raise ValueError('merge_angle must be between 0 and 90 degrees')
    mask=np.asarray(image)<threshold
    skeleton=skeletonize(mask, method=method)
    skeleton=prune_skeleton(skeleton, mask, prune_ratio)
    raw_paths=graph_paths(skeleton)
    strokes=merge_paths(raw_paths, mask, merge_angle)
    result=[]
    for stroke_pts, parts in strokes:
        # Preserve the original skeleton pixels for fidelity/error checks.
        curves=fit_path(stroke_pts,tolerance,image.width-1,epsilon)
        result.append({'skeleton':stroke_pts,'curves':curves,'parts':parts})
    return skeleton,result

def svg_for(paths,size):
    colors=['#166c59','#aa4f37','#3e6ab1','#9a6b17','#8c4a97','#168493']
    elements=[]
    for i,path in enumerate(paths):
        for c in path['curves']:
            a,b,d,e=c
            elements.append(f'<path d="M {a[0]:.3f} {a[1]:.3f} C {b[0]:.3f} {b[1]:.3f} {d[0]:.3f} {d[1]:.3f} {e[0]:.3f} {e[1]:.3f}" stroke="{colors[i%len(colors)]}" fill="none" stroke-width="1.5" stroke-linecap="round"/>')
            if a==b==d==e: elements.append(f'<circle cx="{a[0]:.3f}" cy="{a[1]:.3f}" r="0.8" fill="{colors[i%len(colors)]}"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}"><rect width="{size}" height="{size}" fill="white"/>{"".join(elements)}</svg>'

def build(font: Path, out: Path, chars: str, size=128, epsilon=.6, tolerance=1.5, method='lee', prune_ratio=0.8, merge_angle=40.0):
    if not 32<=size<=1024: raise ValueError('size must be between 32 and 1024')
    font=font.expanduser().resolve(strict=True)
    if out.exists(): raise FileExistsError(f'{out} already exists; choose a new output directory')
    # Complete all processing before creating output, so a bad font leaves no partial dataset.
    samples=[]; errors=[]
    for char in dict.fromkeys(chars):
        try:
            image=render(font,char,size); skeleton,paths=process(image,epsilon,tolerance,method=method,prune_ratio=prune_ratio,merge_angle=merge_angle)
            samples.append((char,image,skeleton,paths))
        except ValueError as e: errors.append({'character':char,'reason':str(e)})
    if not samples: raise ValueError('No supported characters; nothing generated')
    out.mkdir(parents=True); (out/'images').mkdir(); (out/'skeletons').mkdir(); (out/'curves').mkdir()
    digest=hashlib.sha256(font.read_bytes()).hexdigest(); records=[]
    for char,image,skeleton,paths in samples:
        key=f'U{ord(char):04X}'; image.save(out/'images'/f'{key}.png')
        Image.fromarray(np.where(skeleton,0,255).astype('uint8')).save(out/'skeletons'/f'{key}.png')
        (out/'curves'/f'{key}.svg').write_text(svg_for(paths,size))
        normalized=[[[[round(float(x)/(size-1),6),round(float(y)/(size-1),6)] for x,y in curve] for curve in path['curves']] for path in paths]
        strokes=[{'curves':curves,'merged_parts':path['parts']} for curves,path in zip(normalized,paths)]
        records.append({'id':key,'character':char,'unicode_name':unicodedata.name(char,''),'image':f'images/{key}.png','skeleton':f'skeletons/{key}.png','svg':f'curves/{key}.svg','size':size,'strokes':strokes,'paths':normalized,'coordinate_system':'normalized image coordinates, x right, y down; pixel centers divided by size-1','semantics':'unordered geometric strokes (each composed of 1+ cubic Bézier curves); not pen trajectory','font_sha256':digest})
    (out/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
    (out/'manifest.json').write_text(json.dumps({'font':str(font),'font_sha256':digest,'size':size,'skeleton_method':method,'prune_ratio':prune_ratio,'merge_angle_deg':merge_angle,'rdp_epsilon_pixels':epsilon,'fit_tolerance_pixels':tolerance,'count':len(records),'skipped':errors,'method':'paper-inspired reimplementation; not authors code','warnings':['Strokes and directions are geometric approximations, not verified pen trajectories or order.','Hebrew isolated letters only; no text shaping or handwriting validation.','Font and dataset use subject to font license.']},ensure_ascii=False,indent=2),encoding='utf8')
    cards=''.join(f'<article><h2>{html.escape(r["character"])} <small>{r["id"]}</small></h2><div><figure><img src="{r["image"]}" alt="rendered glyph"><figcaption>Raster</figcaption></figure><figure><img src="{r["skeleton"]}" alt="skeleton"><figcaption>Skeleton</figcaption></figure><figure><img src="{r["svg"]}" alt="fitted curves"><figcaption>Fitted strokes</figcaption></figure></div><p>{len(r["strokes"])} strokes · {sum(len(s["curves"]) for s in r["strokes"])} cubic segments</p></article>' for r in records)
    (out/'index.html').write_text('''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Hebrew centerline prototype</title><style>body{background:#f4f5f0;color:#20362e;font:15px system-ui;margin:2rem}main{max-width:1100px;margin:auto}h1{font-family:Georgia}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:white;border:1px solid #dce4dc;padding:16px;border-radius:10px}article>div{display:flex;gap:8px}figure{margin:0;width:33%;text-align:center}img{width:100%;border:1px solid #eee}figcaption,small,p{color:#687b70;font-size:12px}h2{margin:0 0 12px}</style></head><body><main><h1>Hebrew glyph → centerline curves</h1><p>Paper-inspired prototype. Colors distinguish merged strokes (each made of 1+ cubic Bézier curves), not verified pen order. y increases downward.</p><section>'''+cards+'</section></main></body></html>',encoding='utf8')
    return records,errors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--characters',default=LETTERS);p.add_argument('--size',type=int,default=128)
    p.add_argument('--epsilon',type=float,default=.6);p.add_argument('--tolerance',type=float,default=1.5)
    p.add_argument('--skeleton-method',choices=('lee','zhang'),default='lee')
    p.add_argument('--prune-ratio',type=float,default=0.8)
    p.add_argument('--merge-angle',type=float,default=40.0)
    a=p.parse_args()
    if a.epsilon<0 or a.tolerance<=0 or a.prune_ratio<0 or not 0<=a.merge_angle<=90: p.error('invalid parameter range')
    try: records,errors=build(a.font,a.output,a.characters,a.size,a.epsilon,a.tolerance,a.skeleton_method,a.prune_ratio,a.merge_angle)
    except (ValueError,FileExistsError,OSError) as e: p.error(str(e))
    print(f'Generated {len(records)} glyphs; skipped {len(errors)}. Open {a.output}/index.html')
    for e in errors: print(f"Skipped {e['character']!r}: {e['reason']}")
if __name__=='__main__': main()
