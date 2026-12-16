#!/usr/bin/env python3
"""Local CASIA browser. Only explicitly paired, unambiguous records are exposed."""
import base64, json, struct, zlib, binascii
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent.parent/'data'
def u16(b,p): return struct.unpack_from('<H',b,p)[0]
def u32(b,p): return struct.unpack_from('<I',b,p)[0]
def label(b):
    if b == b'\xff\xff': return '�'
    return b.rstrip(b'\x00').decode('gbk','replace')
def png(w,h,pixels):
    def chunk(t,d): return struct.pack('>I',len(d))+t+d+struct.pack('>I',binascii.crc32(t+d)&0xffffffff)
    raw=b''.join(b'\0'+pixels[y*w:(y+1)*w] for y in range(h))
    return 'data:image/png;base64,'+base64.b64encode(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')).decode()
def gnt(path):
    b=path.read_bytes(); pos=0; result={}
    while pos<len(b):
        size=u32(b,pos); w=u16(b,pos+6); h=u16(b,pos+8)
        if size != 10+w*h or pos+size>len(b): raise ValueError('Invalid GNT record')
        tag=label(b[pos+4:pos+6]); result.setdefault(tag,[]).append((w,h,b[pos+10:pos+size])); pos+=size
    return result
def pot(path):
    b=path.read_bytes(); pos=0; result={}
    while pos<len(b):
        size=u16(b,pos); tag=label(b[pos+2:pos+4][::-1]); count=u16(b,pos+6)
        if size<12 or pos+size>len(b) or (size-8)%4: raise ValueError('Invalid POT record')
        strokes=[]; stroke=[]; ended=False
        for off in range(pos+8,pos+size,4):
            x,y=struct.unpack_from('<hh',b,off)
            if (x,y)==(-1,-1): ended=True; break
            if (x,y)==(-1,0):
                if stroke: strokes.append(stroke); stroke=[]
            else: stroke.append([x,y])
        if not ended or len(strokes)!=count: raise ValueError('Invalid POT strokes')
        result.setdefault(tag,[]).append(strokes); pos+=size
    return result
def dgrl(path):
    b=path.read_bytes(); head=u32(b,0); code_len=u16(b,head-4); bits=u16(b,head-2)
    if code_len!=2 or bits!=8: raise ValueError('Only 8-bit GB DGRL supported')
    height,width,n=struct.unpack_from('<III',b,head); p=head+12; lines=[]
    for _ in range(n):
        nchar=u32(b,p); p+=4; text=''.join(label(b[p+i:p+i+2]) for i in range(0,nchar*2,2)); p+=nchar*2
        top,left,h,w=struct.unpack_from('<IIII',b,p); p+=16
        pixels=b[p:p+w*h]; p+=w*h
        if len(pixels)!=w*h or top+h>height or left+w>width: raise ValueError('Invalid DGRL')
        lines.append(dict(text=text,top=top,left=left,h=h,w=w,pixels=pixels))
    return dict(width=width,height=height,lines=lines)
def wptt(path):
    b=path.read_bytes(); p=u32(b,0); sample,page,n=struct.unpack_from('<III',b,p); p+=12; strokes=[]
    for _ in range(n):
        count=u16(b,p); p+=2; points=[]
        for i in range(count): points.append(list(struct.unpack_from('<HH',b,p))); p+=4
        strokes.append(points)
    count=u16(b,p); p+=2; lines=[]
    for _ in range(count):
        n=u16(b,p); p+=2; ids=struct.unpack_from('<'+'H'*n,b,p); p+=2*n
        nchar=u16(b,p); p+=2; text=''.join(label(b[p+i:p+i+2]) for i in range(0,nchar*2,2)); p+=nchar*2
        if any(i>=len(strokes) for i in ids): raise ValueError('Invalid WPTT stroke index')
        lines.append(dict(text=text,strokes=[strokes[i] for i in ids]))
    return dict(page=page,lines=lines)

G=gnt(DATA/'1241-f.gnt'); P=pot(DATA/'1241.pot')
# A repeated label has no unique occurrence correspondence; exclude it.
CHARS=sorted(k for k in G.keys() & P.keys() if len(G[k])==len(P[k])==1 and k and '�' not in k)
PAGES={}
for offline in sorted(DATA.glob('1241-P*.dgrl')):
    online=offline.with_suffix('.wptt')
    if not online.exists(): continue
    d=dgrl(offline); w=wptt(online)
    lines=[(i,j) for i,a in enumerate(d['lines']) for j,b in enumerate(w['lines']) if a['text'] and '�' not in a['text'] and a['text']==b['text'] and sum(x['text']==a['text'] for x in d['lines'])==sum(x['text']==a['text'] for x in w['lines'])==1]
    PAGES[offline.stem]=(d,w,lines)

class Handler(BaseHTTPRequestHandler):
    def send(self,data,typ='application/json; charset=utf-8',status=200):
        if isinstance(data,dict): data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        q=urlsplit(self.path); args=parse_qs(q.query)
        try:
            if q.path=='/': return self.send((ROOT/'static/index.html').read_bytes(),'text/html; charset=utf-8')
            if q.path=='/api/index': return self.send(dict(characters=CHARS,pages=[dict(id=page,lines=[dict(id=i,text=d['lines'][a]['text'],offline=a+1,online=b+1) for i,(a,b) in enumerate(lines)],offlineLines=len(d['lines']),onlineLines=len(w['lines'])) for page,(d,w,lines) in PAGES.items()]))
            if q.path=='/api/character':
                tag=args.get('tag',[''])[0]
                if tag not in CHARS: raise ValueError('Unknown character')
                w,h,pixels=G[tag][0]; return self.send(dict(text=tag,image=png(w,h,pixels),strokes=P[tag][0]))
            if q.path=='/api/line':
                page=args.get('page',[''])[0]; i=int(args.get('id',['-1'])[0])
                if page not in PAGES: raise ValueError('Unknown page')
                d,w,lines=PAGES[page]
                if not 0<=i<len(lines): raise ValueError('Unknown line')
                a,b=lines[i]; line=d['lines'][a]; return self.send(dict(text=line['text'],image=png(line['w'],line['h'],line['pixels']),strokes=w['lines'][b]['strokes'],offline=a+1,online=b+1))
            return self.send(b'Not found','text/plain',404)
        except (ValueError,IndexError): return self.send(b'Bad request','text/plain',400)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8000); args=parser.parse_args()
    print(f'http://127.0.0.1:{args.port} — {len(CHARS)} character matches, {sum(len(x[2]) for x in PAGES.values())} exact transcript line matches across {len(PAGES)} pages',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
