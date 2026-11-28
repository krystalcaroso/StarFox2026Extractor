#!/usr/bin/env python3
"""Export the game's fonts (_vrender_font_t; Mario Kart Live: Home Circuit: _vrender_font_file_t) as plain .ttf/.otf files.

Each *.ttf.import / *.otf.import wraps the original font file unchanged in its `data` buffer.

usage: python -I tools/font_export.py extracted fonts_out [--force]
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typedb, vbin

MAGIC = (b'\x00\x01\x00\x00', b'OTTO', b'true', b'ttcf')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    typedb.use_for(a.src)                # the game's own type database (Home Circuit); Star Fox: unchanged
    n = 0
    for imp in sorted(glob.glob(os.path.join(a.src, '**', '*.[ot]tf.import'), recursive=True)):
        img, dec, res = vbin.decode_file(imp)
        v = res[0]['value']
        assert v and v.get('$type') in ('_vrender_font_t', '_vrender_font_file_t'), imp
        b = v['data']
        start = b['seg_off'][0] + b['seg_off'][1]
        data = open(imp, 'rb').read()[start:start + b['size']]
        assert data[:4] in MAGIC and len(data) == b['size'], imp
        out = os.path.join(a.out, os.path.relpath(imp, a.src)[:-len('.import')])
        if os.path.exists(out) and not a.force: continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + '.part', 'wb') as f: f.write(data)
        os.replace(out + '.part', out)
        n += 1
        print(os.path.relpath(out, a.out), len(data), v.get('glyph_range', '-').replace('k_vtext_glyph_range_', ''))
    print('written', n)

if __name__ == '__main__':
    main()
