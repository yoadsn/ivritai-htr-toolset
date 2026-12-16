import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from archive.hebrew_bezier.generate import graph_paths, fit_path, process, prune_skeleton, merge_paths, build, render
from scipy.spatial import cKDTree

class ExtractionTests(unittest.TestCase):
    def test_junction_edges(self):
        a=np.zeros((7,7),bool);a[3,1:6]=True;a[1:6,3]=True
        paths=graph_paths(a)
        edges=[tuple(sorted((a,b))) for p in paths for a,b in zip(p,p[1:])]
        self.assertEqual(len(paths),4)
        self.assertEqual(len(edges),8)
        self.assertEqual(len(edges),len(set(edges)))
    def test_loop_and_dot(self):
        a=np.zeros((8,8),bool);a[1,1:5]=True;a[4,1:5]=True;a[1:5,1]=True;a[1:5,4]=True;a[7,7]=True
        paths=graph_paths(a)
        self.assertTrue(any(len(p)>2 and p[0]==p[-1] for p in paths))
        self.assertIn([(7,7)],paths)
    def test_curve_endpoints(self):
        curves=fit_path([(0,0),(1,1),(2,0)],limit=2)
        self.assertEqual(curves[0][0],[0,0]);self.assertEqual(curves[-1][-1],[2,0])
        self.assertTrue(all(0<=v<=2 for c in curves for pt in c for v in pt))
    def test_mem_curves_stay_near_original_skeleton(self):
        font=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
        if not font.exists(): self.skipTest('System test font unavailable')
        image=render(font,'מ',128)
        _,paths=process(image,tolerance=1.5)
        for path in paths:
            tree=cKDTree(path['skeleton'])
            for curve in path['curves']:
                c=np.asarray(curve)
                t=np.linspace(0,1,400)[:,None]
                points=(1-t)**3*c[0]+3*(1-t)**2*t*c[1]+3*(1-t)*t**2*c[2]+t**3*c[3]
                distances,_=tree.query(points)
                self.assertLessEqual(float(distances.max()),1.55)
    def test_archive_font_preview(self):
        from archive.hebrew_bezier.viewer import fonts, characters, example, ARCHIVE
        if not ARCHIVE.exists(): self.skipTest('Font archive unavailable')
        name=next(f for f in fonts() if f.endswith('/Alef-Regular.ttf'))
        self.assertIn('מ',characters(name))
        data=example(name,'מ',128,.6,1.5,128)
        self.assertTrue(data['raster'].startswith('data:image/png;base64,'))
        self.assertGreater(data['segmentCount'],0)
        # Regression: Alef-Regular ש should not split into Y-forks at flat stroke caps.
        shin=example(name,'ש',128,.6,1.5,128)
        self.assertEqual(shin['pathCount'],2)
        shin_legacy=example(name,'ש',128,.6,1.5,128,method='zhang',prune=0.0)
        self.assertGreater(shin_legacy['pathCount'],shin['pathCount'])
        # Tangent merging collapses Alef-Regular א (5 edges -> 3 strokes) and ד (3 -> 2).
        alef=example(name,'א',128,.6,1.5,128)
        self.assertEqual(alef['rawPathCount'],5)
        self.assertEqual(alef['strokeCount'],3)
        alef_unmerged=example(name,'א',128,.6,1.5,128,merge_angle=0.0)
        self.assertEqual(alef_unmerged['strokeCount'],5)
        dalet=example(name,'ד',128,.6,1.5,128)
        self.assertEqual(dalet['rawPathCount'],3)
        self.assertEqual(dalet['strokeCount'],2)
    def test_merge_paths_crossing_and_t_junction(self):
        # X-crossing of two perpendicular strokes should merge 4 edges -> 2 strokes.
        mask=np.zeros((41,41),bool);mask[18:23,4:37]=True;mask[4:37,18:23]=True
        skel=np.zeros((41,41),bool);skel[20,5:36]=True;skel[5:36,20]=True
        raw=graph_paths(skel)
        self.assertEqual(len(raw),4)
        merged=merge_paths(raw,mask,max_angle_deg=40.0)
        self.assertEqual(len(merged),2)
        self.assertEqual(sorted(parts for _,parts in merged),[2,2])
    def test_spur_pruning_preserves_main_stroke(self):
        # Thick vertical bar (half-width ~5) with a 3px side spur in its skeleton.
        mask=np.zeros((40,40),bool);mask[4:36,15:26]=True
        skel=np.zeros((40,40),bool);skel[6:34,20]=True;skel[20,21:24]=True
        pruned=prune_skeleton(skel,mask,prune_ratio=0.8)
        self.assertEqual(len(graph_paths(pruned)),1)
        self.assertEqual(int(pruned.sum()),28)
    def test_invalid_skeleton_params(self):
        img=Image.new('L',(32,32),255)
        with self.assertRaises(ValueError): process(img,method='unknown')
        with self.assertRaises(ValueError): process(img,prune_ratio=-0.1)
        with self.assertRaises(ValueError): process(img,merge_angle=-1.0)
        with self.assertRaises(ValueError): process(img,merge_angle=95.0)
    def test_blank_image(self):
        skeleton,paths=process(Image.new('L',(32,32),255))
        self.assertFalse(skeleton.any());self.assertEqual(paths,[])
    def test_generated_examples_and_no_overwrite(self):
        font=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
        if not font.exists(): self.skipTest('System test font unavailable')
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'out';records,skipped=build(font,dest,'אב',64)
            self.assertEqual(len(records),2);self.assertFalse(skipped)
            for r in records:
                self.assertTrue((dest/r['image']).is_file());self.assertTrue((dest/r['svg']).is_file())
                self.assertTrue(r['paths'])
                self.assertEqual(len(r['strokes']),len(r['paths']))
                self.assertTrue(all(len(s['curves'])>=1 for s in r['strokes']))
                self.assertTrue(all(0<=v<=1 for path in r['paths'] for c in path for pt in c for v in pt))
            self.assertEqual(len((dest/'samples.jsonl').read_text().splitlines()),2)
            with self.assertRaises(FileExistsError):build(font,dest,'א',64)

if __name__=='__main__': unittest.main()
