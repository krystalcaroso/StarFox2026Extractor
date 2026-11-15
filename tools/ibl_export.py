#!/usr/bin/env python3
"""Export the baked reflection probes (*.ibl, _vrender_stored_probe_t) as equirectangular Radiance HDR images.

Format (from the engine's shaders: ibl/cube_to_octahedral.comp writes it, main.frag reads it):
  texture: BC7 (unorm) 2D array, linear layout, 2 layers x N mips. Each layer is one hemisphere in a 45-degree-rotated
    hemi-octahedral square: layer 0 = +Z (up, engine space is Z-up), layer 1 = -Z; the horizon is the border.
    For a direction (X, Y, Z), s = |X| + |Y| + |Z|:
      x (horizontal) = 0.5 + (X - Y) / 2s  if Z >= 0,  0.5 + (Y - X) / 2s  if Z < 0
      y (vertical)   = 0.5 + (X + Y) / 2s
    (main.frag: TEX.LL ARRAY_2D operands {layer, x} {y, lod}; lod = roughness * 8, so mip m is prefiltered for
    roughness m / 8.)
  decode: c = rgb * a;  radiance = c / (1 - max(c)) * scale  (an inverse Reinhard on the largest channel).
    The per-probe scale is close to `rgbm_exposure` (fitting against the probe's own ambient cube gives a median of
    1.1x); images are written without it, so a sky is ~1, and the value is listed in _index.csv.
  diffuse_coefficients: 6 RGB values, an ambient cube (+X, -X, +Y, -Y, +Z, -Z irradiance) in the same scaled units.

Output: <out>/<path>.hdr, equirectangular (2:1), laid out like Blender's World > Environment Texture: centre column
= +X, then +Y to the left, top row = +Z. The glTF exports import into Blender in engine axes, so the maps line up with
the levels. <out>/_index.csv lists each probe with its folder (usually the level it was baked for), rgbm_exposure and
ambient cube. Probes whose texture is all zero are listed and skipped.

usage: python -I tools/ibl_export.py extracted ibl_out [--width 2048] [--mips] [--raw] [--filter S] [--force]
  --mips   also write each prefiltered mip as <path>.roughNNN.hdr (roughness m/8, width halving with the source)
  --raw    also write the decoded source layers side by side (<path>.octa.hdr: +Z hemisphere left, -Z right)
"""
import argparse, csv, glob, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vbin
from texture_export import write_hdr

FLOOR = 1.0 / 255                     # 1 - max(c) floor: an encoded 1.0 would otherwise decode to infinity


def load(imp):
    v = vbin.decode_file(imp)[2][0]['value']
    assert v.get('$type') == '_vrender_stored_probe_t', imp
    be = v['texture']['backend'][8]
    assert be['format'] == 'k_vgpu_format_bc7_unorm_block' and be['layout'] == 0, (imp, be['format'], be['layout'])
    raw = open(imp[:-len('.import')] + '.0.nvn_gen2.raw', 'rb').read()
    assert len(raw) >= be['slice_bytes'] * be['array_layers'], imp
    return v, be, raw


def mip(raw, be, level):
    """Encoded RGBA float array (layers, size, size, 4) of one mip."""
    size = max(1, be['width'] >> level); blocks = max(1, (size + 3) // 4) * 4
    out = []
    for L in range(be['array_layers']):
        off = L * be['slice_bytes'] + be['mip_offsets'][level]
        im = Image.frombytes('RGBA', (blocks, blocks), raw[off:off + blocks * blocks], 'bcn', 7)
        out.append(np.asarray(im).astype(np.float32)[:size, :size] / 255)
    return np.stack(out)


def decode(rgba):
    c = rgba[..., :3] * rgba[..., 3:4]
    return c / np.maximum(1 - c.max(-1, keepdims=True), FLOOR)


def octa_coords(d):
    """Directions (..., 3) -> (layer, x, y) with x, y in [0, 1]."""
    X, Y, Z = d[..., 0], d[..., 1], d[..., 2]
    s = np.abs(X) + np.abs(Y) + np.abs(Z)
    up = Z >= 0
    x = np.where(up, 0.5 + (X - Y) / (2 * s), 0.5 + (Y - X) / (2 * s))
    y = 0.5 + (X + Y) / (2 * s)
    return (~up).astype(np.int64), x, y


def sample(layers, layer, x, y):
    """Bilinear sample of the encoded layers (texel i at i / (size - 1), as the bake writes them), then decode."""
    n = layers.shape[1]
    fx = np.clip(x, 0, 1) * (n - 1); fy = np.clip(y, 0, 1) * (n - 1)
    x0 = np.minimum(fx.astype(np.int64), n - 2) if n > 1 else np.zeros_like(fx, np.int64)
    y0 = np.minimum(fy.astype(np.int64), n - 2) if n > 1 else np.zeros_like(fy, np.int64)
    x1 = np.minimum(x0 + 1, n - 1); y1 = np.minimum(y0 + 1, n - 1)
    tx = (fx - x0)[..., None]; ty = (fy - y0)[..., None]
    g = lambda yy, xx: layers[layer, yy, xx]
    rgba = (g(y0, x0) * (1 - tx) + g(y0, x1) * tx) * (1 - ty) + (g(y1, x0) * (1 - tx) + g(y1, x1) * tx) * ty
    return decode(rgba)


def equirect_dirs(w):
    """Blender equirectangular: u = -atan2(y, x) / 2pi + 0.5, v = elevation / pi + 0.5, row 0 = top."""
    h = w // 2
    u = (np.arange(w) + 0.5) / w; v = 1 - (np.arange(h) + 0.5) / h
    phi = (0.5 - u)[None, :] * 2 * np.pi; th = (v - 0.5)[:, None] * np.pi
    return np.stack([np.cos(th) * np.cos(phi), np.cos(th) * np.sin(phi), np.sin(th) * np.ones_like(phi)], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('extracted'); ap.add_argument('out')
    ap.add_argument('--width', type=int, default=2048, help='equirectangular width (height = width / 2)')
    ap.add_argument('--mips', action='store_true'); ap.add_argument('--raw', action='store_true')
    ap.add_argument('--filter'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    imps = sorted(p for p in glob.glob(os.path.join(a.extracted, 'data', '**', '*.ibl.import'), recursive=True)
                  if not os.path.basename(p).startswith('._') and (not a.filter or a.filter in p))
    dirs = {}
    rows = []; n = empty = 0
    for imp in imps:
        rel = os.path.relpath(imp, a.extracted)[:-len('.ibl.import')]
        v, be, raw = load(imp)
        cube = [[c['x'], c['y'], c['z']] for c in v.get('diffuse_coefficients') or []]
        ex = v.get('rgbm_exposure') or 0.0
        row = [rel + '.hdr', os.path.basename(os.path.dirname(rel)), ex] + [round(x, 8) for c in cube for x in c]
        L0 = mip(raw, be, 0)
        if not L0[..., 3].any() or not L0[..., :3].any():
            rows.append(row[:1] + ['(empty: all zero)'] + row[1:]); empty += 1; continue
        rows.append(row[:1] + [''] + row[1:])
        out = os.path.join(a.out, rel + '.hdr')
        if os.path.exists(out) and not a.force: continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        levels = range(be['mip_levels']) if a.mips else [0]
        for m in levels:
            w = max(16, a.width >> m)
            if w not in dirs: dirs[w] = (equirect_dirs(w), octa_coords(equirect_dirs(w)))
            Lm = L0 if m == 0 else mip(raw, be, m)
            img = sample(Lm, *dirs[w][1])
            p = out if m == 0 else os.path.join(a.out, rel + '.rough%03d.hdr' % round(100 * m / 8))
            write_hdr(p, img.astype(np.float32))
        if a.raw:
            write_hdr(os.path.join(a.out, rel + '.octa.hdr'), np.concatenate([decode(L0[0]), decode(L0[1])], 1).astype(np.float32))
        n += 1
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, '_index.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['hdr', 'note', 'folder', 'rgbm_exposure'] +
                   ['ambient_%s_%s' % (ax, ch) for ax in ('px', 'nx', 'py', 'ny', 'pz', 'nz') for ch in 'rgb'])
        w.writerows(rows)
    print('probes', len(imps), 'written', n, 'empty', empty)


if __name__ == '__main__':
    main()
