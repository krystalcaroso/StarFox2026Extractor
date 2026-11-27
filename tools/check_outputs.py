#!/usr/bin/env python3
"""Check the exported outputs for broken or incomplete files.

Walks the output folders and writes one CSV row per problem (path, kind, severity, check, detail), then prints a
summary. Severity: error = broken file or missing output; warn = suspicious but possibly intended.

  glb   (models_out, anims_out, levels_out, cinematics_out): GLB header and chunk sizes; every index (buffer views, accessors,
        meshes, materials, textures, images, samplers, nodes, skins, animations) points at something that exists;
        accessors fit inside their buffer views and views inside the buffer; node tree has no cycles or shared
        children; skins have one inverse bind matrix per joint; animation samplers have matching key counts;
        POSITION and animation inputs carry min/max; every image file exists. Warnings: no meshes, no animation
        (anims_out), untextured materials (counted per file).
        --deep also reads the binary data: NaN/Inf in float accessors, keyframe times that do not increase, index values past the vertex count,
        joint indices past the skin's joint count.
  png  (textures_out): signature, IHDR size, IEND present (catches truncated files); --deep decodes them.
  hdr  (textures_out, ibl_out): Radiance header, resolution, pixel data complete.
  flac  (audio_out): signature and STREAMINFO (sample rate, sample count); --deep decodes them with ffmpeg.
  ttf / otf (fonts_out): font signature.     csv (text_out etc.): parses, constant column count.
  m3u   (audio_out/_playlists): every entry resolves to a file.
  index files: anims_out/_index.csv, levels_out/_index.csv, cinematics_out/_index.csv (glb and sidecar .json),
        audio_plan.csv and each audio_out/vo/*/_lines.csv: every output they list exists.

usage: python -I tools/check_outputs.py [root] [--only models_out,anims_out,...] [--deep] [-j N]
                                        [--report work/check_outputs.csv]
       root defaults to the project folder (the one containing tools/).
"""
import argparse, csv, json, math, os, shutil, struct, subprocess, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import unquote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ('models_out', 'anims_out', 'levels_out', 'cinematics_out', 'textures_out', 'ibl_out', 'audio_out', 'fonts_out', 'text_out')
COMP = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
NP_DTYPE = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
DEEP = [False]


# ---- glb ------------------------------------------------------------------------------------------------------------
def check_glb(path):
    P = []
    def err(check, detail=''): P.append(('error', check, detail))
    def warn(check, detail=''): P.append(('warn', check, detail))
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        h = f.read(20)
        if len(h) < 20: return [('error', 'header', 'file too short (%d bytes)' % size)]
        magic, ver, total, jlen, jtype = struct.unpack('<IIIII', h)
        if magic != 0x46546C67 or ver != 2: return [('error', 'header', 'not a glTF 2.0 binary')]
        if total != size: err('header', 'length %d != file size %d (truncated?)' % (total, size))
        if jtype != 0x4E4F534A: return P + [('error', 'header', 'first chunk is not JSON')]
        try: g = json.loads(f.read(jlen))
        except Exception as e: return P + [('error', 'json', str(e)[:200])]
        binlen = 0; bin_off = 20 + jlen
        if bin_off < size:
            f.seek(bin_off); ch = f.read(8)
            if len(ch) == 8:
                binlen, btype = struct.unpack('<II', ch)
                if btype != 0x004E4942: err('header', 'second chunk is not BIN')
                if bin_off + 8 + binlen > size: err('header', 'BIN chunk runs past end of file')

    def arr(k): return g.get(k) or []
    def ref(kind, i, where):
        if not isinstance(i, int) or not (0 <= i < len(arr(kind))):
            err('index', '%s -> %s[%s] (have %d)' % (where, kind, i, len(arr(kind)))); return False
        return True

    bufs = arr('buffers')
    for i, b in enumerate(bufs):
        if 'uri' not in b and i == 0 and b.get('byteLength', 0) > binlen:
            err('buffer', 'buffers[0].byteLength %d > BIN chunk %d' % (b.get('byteLength', 0), binlen))
    for i, v in enumerate(arr('bufferViews')):
        if not ref('buffers', v.get('buffer'), 'bufferViews[%d]' % i): continue
        end = v.get('byteOffset', 0) + v.get('byteLength', 0)
        if end > bufs[v['buffer']].get('byteLength', 0):
            err('bounds', 'bufferViews[%d] ends at %d, buffer is %d' % (i, end, bufs[v['buffer']].get('byteLength', 0)))
    views = arr('bufferViews')
    for i, a in enumerate(arr('accessors')):
        w = 'accessors[%d]' % i
        cs, nc = COMP.get(a.get('componentType')), NCOMP.get(a.get('type'))
        if not cs or not nc: err('accessor', '%s bad componentType/type' % w); continue
        if a.get('count', 0) <= 0: err('accessor', '%s count %s' % (w, a.get('count')))
        if 'bufferView' in a and ref('bufferViews', a['bufferView'], w):
            v = views[a['bufferView']]; el = cs * nc
            stride = v.get('byteStride') or el
            need = a.get('byteOffset', 0) + stride * (a.get('count', 1) - 1) + el
            if need > v.get('byteLength', 0): err('bounds', '%s needs %d bytes, view has %d' % (w, need, v.get('byteLength', 0)))
        sp = a.get('sparse')
        if sp:
            ref('bufferViews', sp.get('indices', {}).get('bufferView'), w + '.sparse.indices')
            ref('bufferViews', sp.get('values', {}).get('bufferView'), w + '.sparse.values')
    acc = arr('accessors')

    for i, im in enumerate(arr('images')):
        if 'uri' in im:
            u = im['uri']
            if u.startswith('data:'): continue
            p = os.path.normpath(os.path.join(os.path.dirname(path), unquote(u)))
            if not os.path.exists(p): err('image', 'missing %s' % u)
        elif 'bufferView' in im: ref('bufferViews', im['bufferView'], 'images[%d]' % i)
        else: err('image', 'images[%d] has neither uri nor bufferView' % i)
    for i, t in enumerate(arr('textures')):
        if 'source' in t: ref('images', t['source'], 'textures[%d]' % i)
        if 'sampler' in t: ref('samplers', t['sampler'], 'textures[%d]' % i)

    untextured = 0
    def tex_refs(x, where):
        n = 0
        if isinstance(x, dict):
            for k, v in x.items():
                if k.endswith('Texture') and isinstance(v, dict) and 'index' in v:
                    ref('textures', v['index'], where + '.' + k); n += 1
                elif k != 'extras': n += tex_refs(v, where)
        return n
    for i, m in enumerate(arr('materials')):
        if tex_refs(m, 'materials[%d]' % i) == 0: untextured += 1
    if untextured: warn('untextured', '%d of %d materials have no texture' % (untextured, len(arr('materials'))))

    for i, me in enumerate(arr('meshes')):
        for j, p in enumerate(me.get('primitives') or []):
            w = 'meshes[%d].primitives[%d]' % (i, j)
            at = p.get('attributes') or {}
            if 'POSITION' not in at: err('mesh', w + ' has no POSITION')
            counts = set()
            for k, v in at.items():
                if ref('accessors', v, '%s.%s' % (w, k)): counts.add(acc[v]['count'])
            if len(counts) > 1: err('mesh', '%s attribute counts differ %s' % (w, sorted(counts)))
            pa = at.get('POSITION')
            if isinstance(pa, int) and 0 <= pa < len(acc) and not ('min' in acc[pa] and 'max' in acc[pa]):
                err('mesh', w + ' POSITION accessor lacks min/max')
            if 'indices' in p: ref('accessors', p['indices'], w + '.indices')
            if 'material' in p: ref('materials', p['material'], w + '.material')
            for t, tg in enumerate(p.get('targets') or []):
                for k, v in tg.items(): ref('accessors', v, '%s.targets[%d].%s' % (w, t, k))

    nodes = arr('nodes'); parent = {}
    for i, n in enumerate(nodes):
        if 'mesh' in n: ref('meshes', n['mesh'], 'nodes[%d]' % i)
        if 'skin' in n: ref('skins', n['skin'], 'nodes[%d]' % i)
        for c in n.get('children') or []:
            if ref('nodes', c, 'nodes[%d].children' % i):
                if c in parent: err('nodes', 'node %d has two parents (%d, %d)' % (c, parent[c], i))
                parent[c] = i
    for i in range(len(nodes)):                       # cycle check: walk up the parent chain
        seen = set(); k = i
        while k in parent:
            if k in seen: err('nodes', 'cycle through node %d' % i); break
            seen.add(k); k = parent[k]
    for s, sc in enumerate(arr('scenes')):
        for n in sc.get('nodes') or []: ref('nodes', n, 'scenes[%d]' % s)
    for i, sk in enumerate(arr('skins')):
        for j in sk.get('joints') or []: ref('nodes', j, 'skins[%d].joints' % i)
        ib = sk.get('inverseBindMatrices')
        if ib is not None and ref('accessors', ib, 'skins[%d]' % i) and acc[ib]['count'] != len(sk.get('joints') or []):
            err('skin', 'skins[%d] has %d joints but %d inverse bind matrices' % (i, len(sk.get('joints') or []), acc[ib]['count']))

    for i, an in enumerate(arr('animations')):
        smp = an.get('samplers') or []
        for j, s in enumerate(smp):
            w = 'animations[%d].samplers[%d]' % (i, j)
            if not (ref('accessors', s.get('input'), w + '.input') and ref('accessors', s.get('output'), w + '.output')): continue
            ia, oa = acc[s['input']], acc[s['output']]
            if not ('min' in ia and 'max' in ia): err('animation', w + ' input lacks min/max')
            k = 3 if s.get('interpolation') == 'CUBICSPLINE' else 1
            if oa['count'] % (ia['count'] * k): err('animation', '%s %d keys but %d outputs' % (w, ia['count'], oa['count']))
        for j, c in enumerate(an.get('channels') or []):
            w = 'animations[%d].channels[%d]' % (i, j)
            if not (isinstance(c.get('sampler'), int) and 0 <= c['sampler'] < len(smp)): err('index', w + ' bad sampler')
            t = c.get('target') or {}
            if 'node' in t: ref('nodes', t['node'], w)

    if not arr('meshes'): warn('content', 'no meshes')
    if os.sep + 'anims_out' + os.sep in path and not arr('animations'): warn('content', 'no animation')
    if DEEP[0] and not any(s == 'error' for s, _, _ in P): P += deep_glb(path, g, bin_off + 8)
    return P

def deep_glb(path, g, base):
    import numpy as np
    P = []
    acc, views = g.get('accessors') or [], g.get('bufferViews') or []
    mm = np.memmap(path, dtype='u1', mode='r')
    def read(i):
        a = acc[i]
        if 'bufferView' not in a: return None
        v = views[a['bufferView']]; cs, nc = COMP[a['componentType']], NCOMP[a['type']]
        stride = v.get('byteStride') or cs * nc
        off = base + v.get('byteOffset', 0) + a.get('byteOffset', 0)
        raw = np.asarray(mm[off:off + stride * (a['count'] - 1) + cs * nc])
        if stride == cs * nc: return raw.view(NP_DTYPE[a['componentType']]).reshape(a['count'], nc)
        return np.lib.stride_tricks.as_strided(raw, (a['count'], cs * nc), (stride, 1)).copy().view(NP_DTYPE[a['componentType']]).reshape(a['count'], nc)
    for i, a in enumerate(acc):
        if a['componentType'] == 5126:
            d = read(i)
            if d is not None and not np.isfinite(d).all():
                P.append(('error', 'data', 'accessors[%d] has %d NaN/Inf values' % (i, int((~np.isfinite(d)).sum()))))
    for i in sorted({s['input'] for an in g.get('animations') or [] for s in an.get('samplers') or []}):
        d = read(i)                                    # glTF: keyframe times must strictly increase
        if d is not None and d.size > 1 and not (np.diff(d[:, 0]) > 0).all():
            P.append(('error', 'data', 'accessors[%d] keyframe times do not strictly increase' % i))
    nodes = g.get('nodes') or []; skins = g.get('skins') or []
    skin_of_mesh = {}
    for n in nodes:
        if 'mesh' in n and 'skin' in n: skin_of_mesh.setdefault(n['mesh'], n['skin'])
    for mi, me in enumerate(g.get('meshes') or []):
        for j, p in enumerate(me.get('primitives') or []):
            nv = acc[p['attributes']['POSITION']]['count']
            if 'indices' in p:
                d = read(p['indices'])
                if d is not None and d.size and int(d.max()) >= nv:
                    P.append(('error', 'data', 'meshes[%d].primitives[%d] index %d >= %d vertices' % (mi, j, int(d.max()), nv)))
            if 'JOINTS_0' in p['attributes'] and mi in skin_of_mesh:
                d = read(p['attributes']['JOINTS_0']); nj = len(skins[skin_of_mesh[mi]].get('joints') or [])
                if d is not None and d.size and int(d.max()) >= nj:
                    P.append(('error', 'data', 'meshes[%d].primitives[%d] joint %d >= %d joints' % (mi, j, int(d.max()), nj)))
    return P


# ---- other file types -----------------------------------------------------------------------------------------------
def check_png(path):
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        h = f.read(33)
        if h[:8] != b'\x89PNG\r\n\x1a\n': return [('error', 'header', 'not a PNG')]
        w, hh = struct.unpack('>II', h[16:24])
        if h[12:16] != b'IHDR' or not w or not hh: return [('error', 'header', 'bad IHDR')]
        f.seek(max(0, size - 12))
        if f.read(12)[4:8] != b'IEND': return [('error', 'truncated', 'no IEND chunk')]
    if DEEP[0]:
        try:
            from PIL import Image
            with Image.open(path) as im: im.load()
        except Exception as e: return [('error', 'decode', str(e)[:200])]
    return []

def check_hdr(path):
    """Radiance header and resolution line; the exporters write flat (non-RLE) RGBE, so the pixel data must be
    exactly width * height * 4 bytes."""
    with open(path, 'rb') as f: h = f.read(512)
    if not (h.startswith(b'#?RADIANCE') or h.startswith(b'#?RGBE')): return [('error', 'header', 'not a Radiance HDR')]
    try:
        i = h.index(b'\n\n') + 2; j = h.index(b'\n', i)
        ya, hh, xa, ww = h[i:j].split(); hh, ww = int(hh), int(ww)
    except Exception: return [('error', 'header', 'no resolution line')]
    data = os.path.getsize(path) - (j + 1)
    if data < ww * hh * 4:
        with open(path, 'rb') as f:
            f.seek(j + 1); rle = f.read(2) == b'\x02\x02'
        if not rle: return [('error', 'truncated', '%d bytes of pixel data, %dx%d needs %d' % (data, ww, hh, ww * hh * 4))]
    return []

def check_flac(path):
    with open(path, 'rb') as f: h = f.read(42)
    if h[:4] != b'fLaC' or len(h) < 42 or (h[4] & 0x7f) != 0: return [('error', 'header', 'not a FLAC / no STREAMINFO')]
    x = int.from_bytes(h[18:26], 'big')
    rate, samples = x >> 44, x & ((1 << 36) - 1)
    P = []
    if not rate: P.append(('error', 'header', 'sample rate 0'))
    if not samples: P.append(('warn', 'content', 'STREAMINFO sample count 0'))
    if DEEP[0]:
        r = subprocess.run([FFMPEG[0], '-v', 'error', '-i', path, '-f', 'null', '-'], capture_output=True, text=True)
        if r.returncode or r.stderr.strip(): P.append(('error', 'decode', (r.stderr.strip() or 'ffmpeg exit %d' % r.returncode)[:200]))
    return P

def check_font(path):
    with open(path, 'rb') as f: h = f.read(4)
    return [] if h in (b'\x00\x01\x00\x00', b'OTTO', b'true', b'ttcf') else [('error', 'header', 'not a TrueType/OpenType font')]

def check_csv(path):
    try:
        with open(path, encoding='utf-8-sig', newline='') as f:
            widths = Counter(len(r) for r in csv.reader(f))
    except Exception as e: return [('error', 'parse', str(e)[:200])]
    if len(widths) > 1: return [('error', 'parse', 'rows have differing column counts %s' % dict(widths))]
    return []

def check_m3u(path):
    P = []; d = os.path.dirname(path)
    for line in open(path, encoding='utf-8-sig'):
        line = line.strip()
        if line and not line.startswith('#') and not os.path.exists(os.path.normpath(os.path.join(d, line))):
            P.append(('error', 'playlist', 'missing %s' % line))
    return P

CHECKS = {'.glb': check_glb, '.png': check_png, '.hdr': check_hdr, '.flac': check_flac, '.ttf': check_font,
          '.otf': check_font, '.csv': check_csv, '.m3u': check_m3u}
FFMPEG = ['ffmpeg']

def job(path):
    try: return path, CHECKS[os.path.splitext(path)[1].lower()](path)
    except Exception as e: return path, [('error', 'crash', '%s: %s' % (type(e).__name__, str(e)[:200]))]

def init(deep, ffmpeg):
    DEEP[0] = deep; FFMPEG[0] = ffmpeg


# ---- index cross-checks ---------------------------------------------------------------------------------------------
def index_checks(root, folders):
    P = []
    def rows(p):
        with open(p, encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
    def need(base, rel, src, what):
        if rel and not os.path.exists(os.path.join(base, rel)): P.append((os.path.join(base, rel), what, 'error', 'missing', 'listed in ' + src))
    if 'anims_out' in folders and os.path.exists(os.path.join(root, 'anims_out', '_index.csv')):
        for r in rows(os.path.join(root, 'anims_out', '_index.csv')):
            if r.get('glb') and not r.get('note'): need(os.path.join(root, 'anims_out'), r['glb'], 'anims_out/_index.csv', 'glb')
            if r.get('model') and r.get('glb') and not r.get('note'):
                need(os.path.join(root, 'models_out'), r['model'] + '.glb', 'anims_out/_index.csv (matched model)', 'glb')
    if 'levels_out' in folders and os.path.exists(os.path.join(root, 'levels_out', '_index.csv')):
        for r in rows(os.path.join(root, 'levels_out', '_index.csv')):
            if not r.get('note'): need(os.path.join(root, 'levels_out'), r['level'].lstrip('/') + '.glb', 'levels_out/_index.csv', 'glb')
            if r.get('missing') not in (None, '', '0'):
                P.append((r['level'], 'level', 'warn', 'missing_models', '%s placed models have no glb: %s' % (r['missing'], r.get('missing_models', ''))))
    if 'cinematics_out' in folders and os.path.exists(os.path.join(root, 'cinematics_out', '_index.csv')):
        c = os.path.join(root, 'cinematics_out')
        for r in rows(os.path.join(c, '_index.csv')):
            if r.get('glb') and not r.get('note'):
                need(c, r['glb'], 'cinematics_out/_index.csv', 'glb'); need(c, r['glb'][:-4] + '.json', 'cinematics_out/_index.csv', 'json')
    if 'audio_out' in folders:
        a = os.path.join(root, 'audio_out')
        plan = os.path.join(root, 'audio_plan.csv')     # audio_map.py output: the list audio_convert.py works from
        if os.path.exists(plan):
            for r in rows(plan): need(a, r.get('flac'), 'audio_plan.csv', 'flac')
        vo = os.path.join(a, 'vo')
        for lang in sorted(os.listdir(vo)) if os.path.isdir(vo) else []:
            lc = os.path.join(vo, lang, '_lines.csv')
            if os.path.exists(lc):
                for r in rows(lc): need(os.path.join(vo, lang), r.get('file'), 'vo/%s/_lines.csv' % lang, 'flac')
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=ROOT)
    ap.add_argument('--only', help='comma-separated output folders (default: %s)' % ','.join(FOLDERS))
    ap.add_argument('--deep', action='store_true', help='also decode images and audio and check glb binary data (slow)')
    ap.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or 'ffmpeg')
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--report', default=os.path.join(ROOT, 'work', 'check_outputs.csv'))
    a = ap.parse_args()
    folders = a.only.split(',') if a.only else list(FOLDERS)
    files = []
    for d in folders:
        for dp, dn, fn in os.walk(os.path.join(a.root, d)):
            files += [os.path.join(dp, f) for f in fn
                      if not f.startswith('._') and os.path.splitext(f)[1].lower() in CHECKS and '.part' not in f]
    print('checking %d files in %s%s' % (len(files), ', '.join(folders), ' (deep)' if a.deep else ''), flush=True)
    out = []; checked = Counter(); bad = Counter(); warned = Counter()
    with ProcessPoolExecutor(a.j, initializer=init, initargs=(a.deep, a.ffmpeg)) as ex:
        for i, (path, probs) in enumerate(ex.map(job, files, chunksize=32), 1):
            rel = os.path.relpath(path, a.root); top = rel.split(os.sep)[0]; checked[top] += 1
            if any(s == 'error' for s, _, _ in probs): bad[top] += 1
            elif probs: warned[top] += 1
            out += [(rel, os.path.splitext(path)[1][1:], s, c, d) for s, c, d in probs]
            if i % 5000 == 0: print(' ', i, len(files), flush=True)
    for p, kind, s, c, d in index_checks(a.root, folders):
        out.append((os.path.relpath(p, a.root) if os.path.isabs(p) else p, kind, s, c, d))
        if s == 'error': bad['(index files)'] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(['path', 'kind', 'severity', 'check', 'detail']); w.writerows(out)
    print('\n%-16s %8s %8s %8s' % ('folder', 'files', 'errors', 'warn'))
    for top in list(folders) + (['(index files)'] if bad['(index files)'] else []):
        print('%-16s %8d %8d %8d' % (top, checked[top], bad[top], warned[top]))
    by = Counter((s, c) for _, _, s, c, _ in out)
    if by:
        print('\nby check:')
        for (s, c), n in sorted(by.items(), key=lambda x: (x[0][0] != 'error', -x[1])): print('  %-5s %-16s %d' % (s, c, n))
    print('\nreport:', a.report)
    sys.exit(1 if any(s == 'error' for _, _, s, _, _ in out) else 0)

if __name__ == '__main__':
    main()
