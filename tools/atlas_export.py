#!/usr/bin/env python3
"""Export texture-atlas entries (_vrender_atlas_t) that don't exist as standalone textures.

An atlas packs several decal textures into the layers of one BC7 2D-array texture
(linear layout, layer i at i * slice_bytes). `keys[i]` is fnv1a64 of the source texture's
path ('/data/....png') and `areas[i]` is its rectangle {atlas_x, atlas_y, atlas_layer, width, height}.
224 of the 266 entries are copies of textures that texture_export.py already writes, so by default
only the other 42 are written to textures_out/<atlas path>/<name>.png. Their source paths aren't
in the archive's file list; 11 of the 18 distinct ones are found in the game's .level/.json/.csv
files (whitebox and boss-folder copies of the laser-damage decals, etc.). The rest are named by key
hex. --all writes every entry.

usage: python -I tools/atlas_export.py extracted textures_out [--all] [--force]
"""
import argparse, glob, json, os, re, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vbin, fastfnv as F

PATH_RX = re.compile(rb'/?data/[^"\x00\n\r]{3,200}?\.(?:png|tga|jpg|hdr|exr|tif|psd)', re.I)

def text_paths(src):
    """Texture paths mentioned in the game's text files."""
    out = set()
    for root, ds, fs in os.walk(src):
        for f in fs:
            if f.endswith(('.level', '.json', '.csv')):
                for m in PATH_RX.findall(open(os.path.join(root, f), 'rb').read()):
                    out.add('/' + m.decode('latin1').lstrip('/'))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--all', action='store_true'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    names = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'names.json')))
    known = {}
    for p in names.values():
        q = '/' + p.lstrip('/')
        if q.endswith('.import'): q = q[:-len('.import')]
        known[F.state(q)] = q
    for q in text_paths(a.src):
        known.setdefault(F.state(q), q)
    n = skipped = 0
    for imp in sorted(glob.glob(os.path.join(a.src, '**', '*.atlas.import'), recursive=True)):
        v = vbin.decode_file(imp)[2][0]['value']
        assert v['$type'] == '_vrender_atlas_t', imp
        be = v['texture']['backend'][8]
        assert be['format'] == 'k_vgpu_format_bc7_unorm_block' and be['layout'] == 0, imp
        raw = open(imp[:-len('.import')] + '.0.nvn_gen2.raw', 'rb').read()
        assert len(raw) == be['data_sizes'], imp
        W, H = be['width'], be['height']
        layers = {}
        rel = os.path.relpath(imp, a.src)[:-len('.import')]
        for key, ar in zip(v['keys'], v['areas']):
            src = known.get(key)
            if src and not a.all and os.path.exists(os.path.join(a.src, src.lstrip('/') + '.import')):
                skipped += 1; continue
            name = os.path.splitext(os.path.basename(src))[0] if src else '%016x' % key
            out = os.path.join(a.out, rel, name + '.png')
            if os.path.exists(out) and not a.force: continue
            L = ar['atlas_layer']
            if L not in layers:
                off = L * be['slice_bytes']
                layers[L] = np.asarray(Image.frombytes('RGBA', (W, H), raw[off:off + W * H], 'bcn', 7))
            px = layers[L][ar['atlas_y']:ar['atlas_y'] + ar['height'], ar['atlas_x']:ar['atlas_x'] + ar['width']]
            if (px[..., 3] == 255).all(): px = px[..., :3]
            os.makedirs(os.path.dirname(out), exist_ok=True)
            Image.fromarray(np.ascontiguousarray(px)).save(out + '.part', format='PNG')
            os.replace(out + '.part', out)
            n += 1
    print('written', n, 'skipped (standalone texture exists)', skipped)

if __name__ == '__main__':
    main()
