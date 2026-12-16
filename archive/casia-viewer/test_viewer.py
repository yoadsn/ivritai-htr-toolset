import tempfile
import struct
import unittest
from pathlib import Path
import server

class ViewerTests(unittest.TestCase):
    def test_pot_tag_byte_order(self):
        # POT stores the two GB bytes in reverse order to the GNT byte sequence.
        record=struct.pack('<H',20)+bytes.fromhex('a1b00000')+struct.pack('<Hhhhhhh',1,1,2,-1,0,-1,-1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.pot'; p.write_bytes(record)
            self.assertEqual(server.pot(p), {'啊': [[[[1,2]]]]})
    def test_real_character_matches(self):
        self.assertGreater(len(server.CHARS), 100)
        self.assertIn('啊',server.CHARS)
        for c in server.CHARS:
            self.assertEqual(len(server.G[c]), 1)
            self.assertEqual(len(server.P[c]), 1)
            self.assertTrue(server.P[c][0])
        w,h,p=server.G['啊'][0]
        self.assertTrue(server.png(w,h,p).startswith('data:image/png;base64,iVBOR'))
    def test_real_line_matches(self):
        self.assertEqual(len(server.PAGES),5)
        for d,w,lines in server.PAGES.values():
            self.assertTrue(lines)
            for a,b in lines:
                self.assertEqual(d['lines'][a]['text'],w['lines'][b]['text'])
                self.assertTrue(w['lines'][b]['strokes'])

if __name__=='__main__': unittest.main()
