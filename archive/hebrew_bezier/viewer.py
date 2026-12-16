"""Local font experiment viewer. Reads fonts directly from the supplied ZIP."""
import argparse
import base64
from functools import lru_cache
import io
import json
from pathlib import Path
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont
from skimage.morphology import skeletonize
from archive.hebrew_bezier.generate import LETTERS, render, process, prune_skeleton

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent.parent/'hebrew-fonts.zip'

def fonts():
    with zipfile.ZipFile(ARCHIVE) as z:
        return sorted(x.filename for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith(('.ttf','.otf')) and x.file_size <= 12_000_000)

@lru_cache(maxsize=16)
def font_bytes(name):
    if name not in fonts(): raise ValueError('Unknown font')
    with zipfile.ZipFile(ARCHIVE) as z: return z.read(name)

@lru_cache(maxsize=64)
def characters(name):
    f=TTFont(io.BytesIO(font_bytes(name)),lazy=True)
    try: cmap=f.getBestCmap() or {}
    finally: f.close()
    return ''.join(c for c in LETTERS if ord(c) in cmap)

def data_url(image):
    b=io.BytesIO();image.save(b,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')

def example(name,char,size,epsilon,tolerance,threshold,method='lee',prune=0.8,merge_angle=40.0):
    if len(char)!=1 or char not in characters(name): raise ValueError('Character unavailable in this font')
    if method not in ('lee','zhang'): raise ValueError('Unknown skeleton method')
    if not 64<=size<=256 or not 0<=epsilon<=4 or not .75<=tolerance<=8 or not 1<=threshold<=254 or not 0<=prune<=2.5 or not 0<=merge_angle<=90: raise ValueError('Parameter outside allowed range')
    img=render(font_bytes(name),char,size)
    raw_mask=np.asarray(img)<threshold
    raw_skel=skeletonize(raw_mask,method=method)
    skel,strokes=process(img,epsilon,tolerance,threshold,method=method,prune_ratio=prune,merge_angle=merge_angle)
    mask=Image.fromarray(np.where(raw_mask,0,255).astype('uint8'))
    skeleton=Image.fromarray(np.where(skel,0,255).astype('uint8'))
    pruned_pixels=max(0,int(raw_skel.sum())-int(skel.sum()))
    raw_parts=sum(s['parts'] for s in strokes)
    return {'character':char,'size':size,'raster':data_url(img),'mask':data_url(mask),'skeleton':data_url(skeleton),'strokes':strokes,'paths':strokes,'strokeCount':len(strokes),'rawPathCount':raw_parts,'pathCount':len(strokes),'segmentCount':sum(len(p['curves']) for p in strokes),'pixelCount':int(skel.sum()),'prunedPixels':pruned_pixels,'method':method,'prune':prune,'mergeAngle':merge_angle}

class Handler(BaseHTTPRequestHandler):
    def respond(self,code,payload,content_type):
        if isinstance(payload,dict): payload=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(payload)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
    def do_GET(self):
        url=urlsplit(self.path);q=parse_qs(url.query)
        try:
            if url.path=='/': return self.respond(200,(ROOT/'viewer.html').read_bytes(),'text/html; charset=utf-8')
            if url.path=='/api/fonts': return self.respond(200,{'fonts':fonts()},'application/json; charset=utf-8')
            if url.path=='/api/characters': return self.respond(200,{'characters':characters(q.get('font',[''])[0])},'application/json; charset=utf-8')
            if url.path=='/api/example':
                result=example(q.get('font',[''])[0],q.get('char',[''])[0],int(q.get('size',['128'])[0]),float(q.get('epsilon',['0.6'])[0]),float(q.get('tolerance',['1.5'])[0]),int(q.get('threshold',['128'])[0]),q.get('method',['lee'])[0],float(q.get('prune',['0.8'])[0]),float(q.get('merge_angle',['40'])[0]))
                return self.respond(200,result,'application/json; charset=utf-8')
            self.respond(404,b'Not found','text/plain')
        except (ValueError,KeyError,OSError,zipfile.BadZipFile) as exc:
            self.respond(400,{'error':str(exc)},'application/json; charset=utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8001);a=p.parse_args()
    if not ARCHIVE.exists(): p.error(f'Missing font archive: {ARCHIVE}')
    print(f'Font viewer: http://127.0.0.1:{a.port} ({len(fonts())} fonts)',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__': main()
