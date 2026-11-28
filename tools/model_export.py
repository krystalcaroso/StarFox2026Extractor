#!/usr/bin/env python3
"""Export veclipse render models (.gr2.import / .fbx.import -> _vrender_model_t) to glTF 2.0 (.glb).

usage: python -I tools/model_export.py <extracted_dir> <out_dir> [--textures textures_out] [--filter SUBSTR] [--lods] [-j N] [--force]

Per draw call, GPU buffer `<model>.<N>.nvn_gen2.raw` (N = draw-call index) holds separate streams at
vertex_data_stream_offsets: [indices, P, C, T, N, (S weights), (S joints), end]
  P  snorm16x4  xyz * quantization_scale + quantization_offset, w = tangent handedness (stored sign)
  C  rgba8 unorm
  T  snorm16x4  uv0.xy, uv1.xy * uv_quantization_scale + uv_quantization_offset
  N  half4      octahedral normal (xy), octahedral tangent (zw), values in [0,1]
  S  u8x4 weights (sum 255), u8x4 joint indices (into the skeleton's bone list)
Indices are u16 or u32 (decided from the stream size; the enum is not reliable).
The skeleton is an embedded Granny file_info blob (`skeleton_data`), see granny_skel.py.
Models are Z-up; a root node rotates them to glTF's Y-up. Units are left as stored.
"""
import argparse, json, os, re, struct, sys, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vbin, granny_skel, shell_fur, sg_defaults

FORMATS = {  # stream letters after the index stream
    'k_vrender_vertex_format_p': 'p', 'k_vrender_vertex_format_ps': 'ps', 'k_vrender_vertex_format_pc': 'pc',
    'k_vrender_vertex_format_pct': 'pct', 'k_vrender_vertex_format_pctn': 'pctn',
    'k_vrender_vertex_format_pctns': 'pctns', 'k_vrender_vertex_format_pctns_bpn': 'pctns',
}
STREAM = {'p': ['P'], 'c': ['C'], 't': ['T'], 'n': ['N'], 's': ['W', 'J']}
STRIDE = {'P': 8, 'C': 4, 'T': 8, 'N': 8, 'W': 4, 'J': 4}

def oct_decode(e):
    e = e * 2.0 - 1.0
    x, y = e[:, 0].copy(), e[:, 1].copy()
    z = 1.0 - np.abs(x) - np.abs(y)
    neg = z < 0
    x[neg], y[neg] = (1 - np.abs(e[neg, 1])) * np.sign(e[neg, 0]), (1 - np.abs(e[neg, 0])) * np.sign(e[neg, 1])
    v = np.stack([x, y, z], 1)
    n = np.linalg.norm(v, axis=1, keepdims=True); n[n == 0] = 1
    return (v / n).astype(np.float32)

class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.g = {'asset': {'version': '2.0', 'generator': 'SF model_export.py'}, 'scene': 0,
                  'scenes': [{'nodes': []}], 'nodes': [], 'meshes': [], 'materials': [],
                  'buffers': [], 'bufferViews': [], 'accessors': []}
    def view(self, data, target=None):
        while len(self.bin) % 4: self.bin.append(0)
        bv = {'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': len(data)}
        if target: bv['target'] = target
        self.bin += data
        self.g['bufferViews'].append(bv)
        return len(self.g['bufferViews']) - 1
    def acc(self, arr, typ, ctype=None, normalized=False, target=34962, minmax=False):
        arr = np.ascontiguousarray(arr)
        ctype = ctype or {np.float32: 5126, np.uint8: 5121, np.uint16: 5123, np.uint32: 5125}[arr.dtype.type]
        a = {'bufferView': self.view(arr.tobytes(), target), 'componentType': ctype,
             'count': int(arr.shape[0]), 'type': typ}
        if normalized: a['normalized'] = True
        if minmax:
            a['min'] = [float(x) for x in arr.min(0)]; a['max'] = [float(x) for x in arr.max(0)]
        self.g['accessors'].append(a)
        return len(self.g['accessors']) - 1
    def node(self, **kw):
        self.g['nodes'].append(kw); return len(self.g['nodes']) - 1
    def write(self, path):
        g = self.g
        for k in [k for k, v in g.items() if v == []]: del g[k]
        while len(self.bin) % 4: self.bin.append(0)
        g['buffers'] = [{'byteLength': len(self.bin)}]
        js = json.dumps(g, separators=(',', ':')).encode()
        js += b' ' * ((4 - len(js) % 4) % 4)
        tmp = path + '.part'
        with open(tmp, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin)))
            f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack('<II', len(self.bin), 0x004E4942)); f.write(self.bin)
        os.replace(tmp, path)

GUIDS = {}      # guid -> '/data/...' path   (work/guid_index.json, see guid_index.py)
LINKS = {}      # mesh guid -> [(model_path, {slot: info})]

def _json(path):
    try: return json.load(open(path, encoding='utf-8', errors='replace'))
    except Exception: return None

# Unbound texture parameters fall back to the shader graph's default (read from the compiled graph's imports)
SG_DEFAULTS = {
    'sg_chr_shared_furcard.shader_graph.import':
        {'_VAHAlpha': '/data/eclipse/characters/shared/textures/t_chr_shared_fur_cards_var.png.import'},
}
# Fur-card graphs (same depth pre-pass, disassembled): a = _VAHAlpha.a at UV0, c = AlphaClip (default 0.5)
#   v = c < 0.5 ? 2a*c : 1 - (2-2a)(1-c);  keep if v >= 0.5   <=>   a >= cutoff(c) below
FURCARD_SGS = ('sg_chr_shared_furcard.shader_graph.import', 'sg_chr_fox_fur.shader_graph.import',
               'sg_chr_shared_feather.shader_graph.import', 'sg_boss_hair.shader_graph.import')   # identical pre-pass (work/nvdisasm/sgfeather_2, sghair_2)
def card_cutoff(c):
    c = min(max(float(c), 1e-6), 1 - 1e-6)
    return min(1.0, 0.25 / c) if c < 0.5 else max(0.0, 1 - 0.25 / (1 - c))

def tinted_cutout_png(cutout_png, color_lin, size=1024):
    """Strand cutout pre-multiplied by a flat colour (sRGB baked into RGB), for viewers that ignore baseColorFactor."""
    c = np.clip(np.asarray(color_lin, np.float64), 0, 1)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    rgb8 = tuple(int(round(x * 255)) for x in srgb)
    out = cutout_png[:-4] + '.tint_%02x%02x%02x.png' % rgb8
    if not os.path.exists(out):
        from PIL import Image
        a = Image.open(cutout_png).getchannel('A').resize((size, size), Image.BILINEAR)
        im = Image.merge('RGBA', [Image.new('L', a.size, v) for v in rgb8] + [a])
        tmp = out + '.%d.part' % os.getpid()
        im.save(tmp, format='PNG', compress_level=6); os.replace(tmp, out)
    return out

def strand_cutout_png(vah_png):
    """Fur-card strand atlas (R/G/B masks, A = strand alpha) -> white RGB + A, cached next to the source."""
    out = vah_png[:-4] + '.cutout.png'
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(vah_png):
        from PIL import Image
        a = np.asarray(Image.open(vah_png).convert('RGBA'))
        o = np.empty_like(a); o[..., :3] = 255; o[..., 3] = a[..., 3]
        tmp = out + '.%d.part' % os.getpid()
        Image.fromarray(o, 'RGBA').save(tmp, format='PNG', compress_level=6); os.replace(tmp, out)
    return out

def masked_png(color_png, mask_png, opacity=1.0):
    """Colour texture + separate greyscale opacity mask -> RGBA (alpha = mask x opacity), cached next to the colour."""
    out = color_png[:-4] + '.%s_masked.png' % os.path.basename(mask_png)[:-4]
    if opacity != 1.0: out = out[:-4] + '_o%03d.png' % round(opacity * 100)
    if not os.path.exists(out) or os.path.getmtime(out) < max(os.path.getmtime(color_png), os.path.getmtime(mask_png)):
        from PIL import Image
        c = Image.open(color_png).convert('RGB'); m = Image.open(mask_png).convert('L')
        if m.size != c.size: m = m.resize(c.size, Image.BILINEAR)
        a = np.asarray(m).astype(np.float32) * float(opacity)
        o = np.dstack([np.asarray(c), np.clip(a + 0.5, 0, 255).astype(np.uint8)])
        tmp = out + '.%d.part' % os.getpid()
        Image.fromarray(o, 'RGBA').save(tmp, format='PNG', compress_level=6); os.replace(tmp, out)
    return out

_SGD = {}
def sg_default(extracted, sg_path):
    """Compiled-in default uniforms / texture bindings of a shader graph (cached; see sg_defaults.py)."""
    if sg_path not in _SGD:
        try: _SGD[sg_path] = sg_defaults.read(os.path.join(extracted, sg_path.lstrip('/')), GUIDS)
        except Exception: _SGD[sg_path] = None
    return _SGD[sg_path]

# Character lens graphs (disassembled, work/nvdisasm/lens_0.sass + lensunlit_0.sass). M = mask texture (sRGB
# BC3, R = projector, G = frame/edge, B = lines), s = scanline texture at (uv * ScanlineScale + (0, time)):
#   C = lerp(lerp(Color_Base, Color_Projector, M.r*Op_Projector), Color_Lines, M.b*Op_Lines)
#   S = (M.g*Op_Edge + Op_Base + M.b*Op_Lines) * s + M.r*Op_Projector
#   out.rgb = (C * emissive_exposure [+ lit Glass_Tint glass, lit graph only]) * sat(S),  out.a = S   (premultiplied)
# Everything except the lighting depends only on UV0, so it bakes into an emissive texture (C) and the
# base texture's alpha (sat(S)); glTF BLEND then gives the same (lit + emissive) * a + dst * (1 - a).
# shader graphs whose default textures are verified (by disassembling the shader) to be plain maps: binding -> role name
DEFAULT_TEX_SGS = {'venom_star.shader_graph.import': {'_texture0': '_Albedo'},
                   # pilot squad torsos: textures compiled into the graph; colours composited by squadron_bake()
                   'chr_squadron.shader_graph.import': {'_albedo': '_albedo', '_normals': '_normals', '_rmao': '_rmao',
                                                        '_sqad': '_sqad'}}   # (texture ^ Contrast * intensity, hue/sat)
LENS_SGS = {'chr_lens_lit.shader_graph.import': ('_emmissive', '_scanlines', '_normalroughness', 'ScanlineScale'),
            'chr_lens.shader_graph.import': ('_texture', '_texture_01', None, 'uniform_float')}
def _u3(v, d):
    return [float(v[k]) for k in 'xyz'] if isinstance(v, dict) and {'x', 'y', 'z'} <= set(v) else list(d)
def lens_bake(mask_png, scan_png, nr_png, U, scale_key, size=1024):
    """-> (base RGBA png, emissive png, normal png or None, orm png or None), cached next to the mask."""
    import hashlib
    from PIL import Image
    cb, cl, cp = (_u3(U.get(k), (0, 0, 0)) for k in ('Color_Base', 'Color_Lines', 'Color_Projector'))
    tint = _u3(U.get('Glass_Tint'), (0, 0, 0))
    f = lambda k, d: float(U[k]) if isinstance(U.get(k), (int, float)) else d
    ob, oe, ol, op = f('Opacity_Base', 0.15), f('Opacity_Edge', 0.5), f('Opacity_Lines', 1.5), f('Opacity_Projector', 0.5)
    sc = f(scale_key, 1.0)
    key = hashlib.sha1(json.dumps([cb, cl, cp, tint, ob, oe, ol, op, sc, os.path.basename(scan_png or ''), size]).encode()).hexdigest()[:10]
    out_b, out_e = mask_png[:-4] + '.lens_%s_base.png' % key, mask_png[:-4] + '.lens_%s_emis.png' % key
    out_n = (nr_png[:-4] + '.lens_n.png') if nr_png else None
    out_o = (nr_png[:-4] + '.lens_orm.png') if nr_png else None
    def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    def enc(c): c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    def save(arr, path, mode):
        tmp = path + '.%d.part' % os.getpid()
        Image.fromarray(np.ascontiguousarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)), mode).save(tmp, format='PNG', compress_level=6)
        os.replace(tmp, path)
    def bilinear(img, u, v):   # repeat-wrapped bilinear sample at texel-space coords
        h, w = img.shape[:2]; x = u * w - 0.5; y = v * h - 0.5
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
        g = lambda yy, xx: img[yy % h, xx % w]
        return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy) + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)
    if not (os.path.exists(out_b) and os.path.exists(out_e)):
        m = lin(np.asarray(Image.open(mask_png).convert('RGB')).astype(np.float64) / 255)   # sRGB texture: sampler linearises
        v, u = np.mgrid[0:size, 0:size]; u = (u + 0.5) / size; v = (v + 0.5) / size
        M = bilinear(m, u, v)
        s = bilinear((np.asarray(Image.open(scan_png).convert('L')).astype(np.float64) / 255)[..., None], u * sc, v * sc)[..., 0] if scan_png else np.ones((size, size))
        r, g_, b = M[..., 0], M[..., 1], M[..., 2]
        t1 = (r * op)[..., None]; t2 = (b * ol)[..., None]
        C = np.array(cb) * (1 - t1) + np.array(cp) * t1
        C = C * (1 - t2) + np.array(cl) * t2
        S = (g_ * oe + ob + b * ol) * s + r * op
        base = np.concatenate([np.broadcast_to(enc(np.array(tint)), (size, size, 3)), np.clip(S, 0, 1)[..., None]], -1)
        save(base, out_b, 'RGBA'); save(enc(C), out_e, 'RGB')
    if nr_png and not (os.path.exists(out_n) and os.path.exists(out_o)):
        a = np.asarray(Image.open(nr_png).convert('RGBA')).astype(np.float64) / 255
        save(a[..., :3], out_n, 'RGB')
        orm = np.stack([np.ones(a.shape[:2]), a[..., 3], np.zeros(a.shape[:2])], -1)   # AO 1, roughness = A, metal 0
        save(orm, out_o, 'RGB')
    return out_b, out_e, out_n, out_o

_IMG_CACHE = {}
def sample_png(png, uv):
    """Nearest-texel sample of an sRGB PNG at UVs (repeat), returned as linear RGB float32."""
    from PIL import Image
    if png not in _IMG_CACHE:
        _IMG_CACHE.clear(); _IMG_CACHE[png] = np.asarray(Image.open(png).convert('RGB')).astype(np.float32) / 255
    im = _IMG_CACHE[png]; h, w = im.shape[:2]
    c = im[np.clip(((uv[:, 1] % 1) * h).astype(int), 0, h - 1), np.clip(((uv[:, 0] % 1) * w).astype(int), 0, w - 1)]
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)

def material_info(extracted, guid):
    p = GUIDS.get(guid)
    info = {'material_guid': guid, 'material': p}
    if p and p.endswith(('.material_instance', '.material')):
        j = _json(os.path.join(extracted, p.lstrip('/')))
        if j:
            for o in j['segments'][0]['exported_objects']:
                if o.get('$guid') != guid: continue
                tex = {}
                for k, v in (o.get('texture_bindings') or {}).items():
                    if isinstance(v, dict) and v.get('texture'):
                        tex[k] = GUIDS.get(v['texture'], v['texture'])
                sg = GUIDS.get(o.get('shader_graph') or '')
                if sg:
                    info['shader_graph'] = sg
                    for k, v in SG_DEFAULTS.get(os.path.basename(sg), {}).items(): tex.setdefault(k, v)
                ub = o.get('uniform_buffer_data') or {}
                info['uniforms'] = {k: v for k, v in ub.items() if k != 'vtable'}
                if sg:   # unset parameters fall back to the graph's compiled-in defaults (sg_defaults.py)
                    sd = sg_default(extracted, sg)
                    if sd:
                        for k, v in sd['uniforms'].items(): info['uniforms'].setdefault(k, v)
                        # default *textures* are only applied where the graph's use of them is known (LENS_SGS);
                        # elsewhere they are recorded: most are black placeholders, others are scaled/masked by
                        # graph logic we haven't ported (applying them blindly makes ~1000 materials glow)
                        unbound = {k: v for k, v in sd['textures'].items() if k not in tex}
                        if unbound:
                            if os.path.basename(sg) in LENS_SGS: tex.update(unbound)
                            elif os.path.basename(sg) in DEFAULT_TEX_SGS:
                                for k, role in DEFAULT_TEX_SGS[os.path.basename(sg)].items():
                                    if k in unbound: tex.setdefault(role, unbound.pop(k))
                                if unbound: info['default_textures'] = unbound
                            else: info['default_textures'] = unbound
                for k, role in DEFAULT_TEX_SGS.get(os.path.basename(sg or ''), {}).items():   # generic binding names
                    if k in tex: tex.setdefault(role, tex.pop(k))                                 # with a known role
                if 'texture_bindings' not in o and isinstance(o.get('textures'), list):
                    tex.update(hc_textures(extracted, o, info))
                info['textures'] = tex
                for k in ('render_type', 'cull_mode', 'shadow_casting'):   # shadow_casting 'only': never drawn visibly
                    if k in o: info[k] = o[k]
                ub = info['uniforms']
                tint = ub.get('Glass_Tint') or ub.get('glass_tint')
                if isinstance(tint, dict) and {'x', 'y', 'z'} <= set(tint): info['glass_tint'] = [tint['x'], tint['y'], tint['z']]
    return info

HC_SLOT_NAMES = {'albedo': '_albedo', 'normals': '_normals', 'roughness, metal, ao packmap': '_rmao', 'emissive': '_emissive'}

def hc_textures(extracted, o, info):
    """Mario Kart Live: Home Circuit material instance: `textures` [{texture, binding_location}] named by its .material
    template's `texture_slot_names` (Albedo, Normals, 'Roughness, Metal, AO Packmap', Emissive -> the Star Fox binding
    names); unbound slots take the template's textures. The template is recorded as `material_template`."""
    tp = GUIDS.get(o.get('material') or '')
    tj = _json(os.path.join(extracted, tp.lstrip('/'))) if tp else None
    t = tj['segments'][0]['exported_objects'][0] if tj else {}
    names = t.get('texture_slot_names') or []
    if tp: info['material_template'] = tp
    if not info.get('uniforms'): info['uniforms'] = {}
    for k, v in (t.get('default_uniform_buffer_data') or {}).items():
        if k != 'vtable': info['uniforms'].setdefault(k, v)
    tex = {}
    for src in (t.get('textures') or [], o['textures']):        # template defaults, then the instance's own
        for b in src:
            if not isinstance(b, dict) or not b.get('texture'): continue
            i = b.get('binding_location', 0)
            nm = names[i] if i < len(names) else 'texture_%d' % i
            key = HC_SLOT_NAMES.get(nm.lower(), '_' + re.sub(r'[^a-z0-9]+', '_', nm.lower()).strip('_'))
            tex[key] = GUIDS.get(b['texture'], b['texture'])
    info['texture_slot_names'] = names
    return tex

def build_links(extracted):
    """Scan .model assets: model GUID -> material overrides per slot."""
    for dp, dn, fn in os.walk(os.path.join(extracted, 'data')):
        for f in fn:
            if not f.endswith('.model') or f.startswith('._'): continue
            j = _json(os.path.join(dp, f))
            if not j: continue
            for o0 in j['segments'][0].get('exported_objects', []):
                # Mario Kart Live: Home Circuit keeps {model, material_overrides} per entry of `lods`
                # (Star Fox .model files may also have `lods`, holding only LOD thresholds)
                for o in [o0] + [l for l in o0.get('lods') or [] if isinstance(l, dict) and l.get('model')]:
                    mg = o.get('model')
                    if not mg: continue
                    slots = {}
                    for mo in o.get('material_overrides', []):
                        ent = {'name': mo.get('name'), 'material_guid': mo.get('material')}
                        slots[mo.get('slot', 0)] = ent
                        if mo.get('name_hash') is not None: slots[('hash', mo['name_hash'])] = ent
                    LINKS.setdefault(mg, []).append(('/' + os.path.relpath(os.path.join(dp, f), extracted), slots))

EXTRACTED = [None]
FUR = [True]
FUR_FACTORS = [True]    # default: card colour / shell metal+AO via material factors (24 clusters);
                        # --fur-baked-colors: pre-tinted card textures + constant fur roughness (for viewers ignoring factors)     # bake shell fur (shell_fur.py); --no-fur leaves the coincident layers untouched
TEXDIR = [None]  # textures_out root (texture_export.py output); None = don't link textures
ROLE_NAMES = {   # glTF role -> binding names (lowercased, leading '_' stripped), in priority order
    'base': ['albedo', 'basecolor', 'base_color', 'diffuse', 'bc_01', 'texture', 'tile_texture_albedo', 'detailed_albedo', 'color', 'macro_albedo'],
    'normal': ['normals', 'normal', 'n_01', 'unique_normal', 'tile_texture_normal', 'tiletexture_normal', 'normal_map', 'macro_normal'],
    'rmao': ['roughness_metal_ao', 'rmao', 'rmao_01', 'tile_texture_rmao', 'tiletexture_rmao', 'macro_rmao'],
    'emissive': ['emissive', 'unique_emissive', 'tiletexture_emissive'],
}

GENERIC = re.compile(r'^texture(_\d+)?$')
SUFFIX_ROLES = {'a': 'base', 'bc': 'base', 'd': 'base', 'albedo': 'base', 'n': 'normal', 'normal': 'normal',
                'rmao': 'rmao', 'e': 'emissive', 'emissive': 'emissive',
                'orm': 'other', 'mask': 'other', 'spt': 'other', 'splat': 'other', 'rsag': 'other', 'h': 'other', 'height': 'other', 'ao': 'other'}

PLACEHOLDER = re.compile(r'^(red|green|blue|black|white|grey|gray)$')
NUMBERED = {'base': '(bc|basecolor_channel)', 'normal': '(n|basenormal_channel)', 'rmao': '(rmao|rmao_channel)'}

def suffix_role(asset_path):
    """'/data/.../x_rmao.png.import' -> 'rmao' (None when the suffix is unknown; 'other' = known non-PBR map:
    also terrain blend masks (x_blend_a, x_blend_b) and engine placeholder fills (/data/game/textures/red.png))."""
    if not asset_path: return None
    stem = os.path.basename(asset_path).split('.')[0].lower()
    if '_blend' in stem or PLACEHOLDER.match(stem): return 'other'
    return SUFFIX_ROLES.get(stem.rsplit('_', 1)[-1]) if '_' in stem else None

def pick_tex(tex, role):
    """Exported PNG for a glTF role from a material's bindings {name (lowercased, no leading '_'): asset path}.
    Generic binding names (_texture, _texture_01, ...) say nothing about the map, so the file suffix decides
    (venom2_unique_blend binds _rmao as _texture and _a as _texture_01)."""
    for n in ROLE_NAMES[role]:
        if GENERIC.match(n) and suffix_role(tex.get(n)) not in (None, role): continue
        png = tex_png(tex.get(n))
        if png: return png
    for n in sorted(tex):
        if GENERIC.match(n) and suffix_role(tex[n]) == role:
            png = tex_png(tex[n])
            if png: return png
    # layered (terrain blend) shaders: _BC_NN / _BaseColor_Channel_NN / _RMAO_NN ... -> the lowest layer present
    pre = NUMBERED.get(role)
    if pre:
        for n in sorted((n for n in tex if re.match(r'^%s_\d+$' % pre, n)), key=lambda n: int(n.rsplit('_', 1)[1])):
            png = tex_png(tex[n])
            if png: return png

def squadron_bake(alb_png, sq_png, u):
    """chr_squadron fragment shader (nvdisasm 0x0660-0x0ad0), baked into the albedo; mask = _sqad RGBA:
    s = sat((mask.b - mask.r) * [Rank >= 1]); col = lerp(Squad_Color, Squad_Shoulder, s)
    m = s + (Rank >= 3 ? 0 : Rank >= 2 ? mask.r : Rank >= 1 ? mask.a : mask.b)
    albedo' = albedo * lerp(1, col, m) * lerp(1, Metal_Badge_Color, mask.g)    (cached next to the albedo)"""
    import hashlib
    from PIL import Image
    def v3(k, d): x = u.get(k) or {}; return np.array([float(x.get(c, d)) for c in 'xyz']) if isinstance(x, dict) else np.full(3, d)
    rank = float(u.get('Rank_Select') or 0.0)
    sc, sh, bd = v3('Squad_Color', 0.0), v3('Squad_Shoulder', 0.0), v3('Metal_Badge_Color', 0.0)
    key = hashlib.md5(repr((rank, sc.round(5).tolist(), sh.round(5).tolist(), bd.round(5).tolist())).encode()).hexdigest()[:10]
    out = alb_png[:-4] + '_sq_%s.png' % key
    if os.path.exists(out): return out
    a = np.asarray(Image.open(alb_png).convert('RGBA')).astype(np.float32) / 255.0
    q = np.asarray(Image.open(sq_png).convert('RGBA').resize((a.shape[1], a.shape[0]))).astype(np.float32) / 255.0
    lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)
    s_ = np.clip((q[..., 2] - q[..., 0]) * (rank >= 1), 0, 1)[..., None]
    col = sc + (sh - sc) * s_
    rm = (0.0 if rank >= 3 else q[..., 0] if rank >= 2 else q[..., 3] if rank >= 1 else q[..., 2])
    m = s_ + np.asarray(rm, np.float32)[..., None] if np.ndim(rm) else s_
    rgb = lin(a[..., :3]) * (1 + (col - 1) * m) * (1 + (bd - 1) * q[..., 1:2])
    a[..., :3] = srgb(np.clip(rgb, 0, 1))
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(out)
    return out


def special_material(extras, tex, has_base):
    """Shader-specific fixes shared with level_export.py -> dict (or None) with optional keys: base / normal (PNG),
    factors (pbrMetallicRoughness values), no_base / no_orm (drop those maps), note (extras to record).
      water shaders (water_far*: WaterColor_* uniforms): colour = WaterColor_Sediment (linear), roughness =
        RoughnessMinimum, ocean normals; the game adds sky reflections + highlights (the viewer's environment)
      splat terrain whose channel-01 albedo is compiled into the graph (katina_ground_plane, corneria grounds):
        the albedo next to the channel-01 RMAO (x_rmao -> x_a)
      cloud cards with a separate opacity mask (cloudcard, cloudcard_cheap, cloudcard_02: _Diffuse RGB + _Mask
        greyscale): the mask x the `opacity` uniform baked into the colour texture's alpha (the other cloudcard
        graphs bind one RGBA texture)"""
    u = extras.get('uniforms') or {}
    hc = os.path.basename(extras.get('material_template') or '')
    if hc.startswith('main'):
        # Home Circuit main*.material (same family as Star Fox's main shader graph, not disassembled for this game):
        # albedo x color (rgba), uv x uv_scale
        col = u.get('color') if isinstance(u.get('color'), dict) else {}
        f = [float(col.get(c, 1.0)) for c in 'xyzw']
        out = {'note': {'hc_main_tint': 'baseColorFactor = color, texture transform = uv_scale (inferred, as Star Fox main)'}}
        if any(abs(x - 1.0) > 1e-4 for x in f): out['base_factor'] = f
        uvs = u.get('uv_scale') if isinstance(u.get('uv_scale'), dict) else {}
        sx, sy = float(uvs.get('x', 1.0)), float(uvs.get('y', 1.0))
        if abs(sx - 1) > 1e-4 or abs(sy - 1) > 1e-4: out['base_xf'] = {'scale': [sx, sy]}
        return out if len(out) > 1 else None
    sg = os.path.basename(extras.get('shader_graph') or '')
    if sg.startswith('main') and ('MainValue' in u or 'color' in u):
        # main*.shader_graph (nvdisasm of main: 0x08e0-0x0a90): albedo = texture x color.rgb x MainValue, alpha x color.w;
        # omitted colour components keep their default 1
        col = u.get('color') if isinstance(u.get('color'), dict) else {}
        mv = u.get('MainValue'); mv = 1.0 if not isinstance(mv, (int, float)) else float(mv)
        f = [float(col.get(c, 1.0)) * mv for c in 'xyz'] + [float(col.get('w', 1.0))]
        # emissive = texture x Emissive_Color x Emissive_Scale (0x0940-0x09f0)
        ec = u.get('Emissive_Color') if isinstance(u.get('Emissive_Color'), dict) else {}
        es = u.get('Emissive_Scale'); es = 1.0 if not isinstance(es, (int, float)) else float(es)
        ef = [float(ec.get(c, 0.0)) * es for c in 'xyz']
        out = {'note': {'main_albedo_scale': 'color.rgb x MainValue', 'main_emissive': 'Emissive_Color x Emissive_Scale'},
               'emissive_factor': ef}
        if any(abs(x - 1.0) > 1e-4 for x in f): out['base_factor'] = f
        return out
    if sg == 'chr_squadron.shader_graph.import':
        alb = tex_png(tex.get('albedo')); sq = tex_png(tex.get('sqad'))
        if alb and sq: return {'base': squadron_bake(alb, sq, u), 'note': {'squadron_bake': 'albedo x squad/rank/badge colours'}}
    if sg == 'venom_star.shader_graph.import':
        # (from the disassembled shader) uv = (uv - (0.65, 0.55)) * tile + (0.65, 0.55); colour * intensity; the
        # texture's alpha is a soft disc that the tile scale fits inside the low-poly planet mesh
        t = u.get('tile') or {}; tx, ty = float(t.get('x', 1.0)), float(t.get('y', 1.0))
        k = u.get('intensity'); k = float(k) if isinstance(k, (int, float)) else 1.0
        return {'factors': {'baseColorFactor': [k, k, k, 1.0]}, 'base_clamp': True,   # clamped sampler: the scaled UVs
                'base_xf': {'scale': [tx, ty], 'offset': [0.65 * (1 - tx), 0.55 * (1 - ty)]}}   # run past 0..1
    if 'cloudcard' in sg and tex.get('mask') and tex.get('diffuse'):
        d, m = tex_png(tex['diffuse']), tex_png(tex['mask'])
        op = u.get('opacity'); op = float(op) if isinstance(op, (int, float)) else 1.0
        if d and m: return {'base': masked_png(d, m, op), 'note': {'alpha_from_mask': tex['mask']}}
    wc = u.get('WaterColor_Sediment') or u.get('WaterColor_Near')
    if isinstance(wc, dict):
        return {'no_base': True, 'no_orm': True,
                'normal': tex_png(tex.get('oceannormals')) or tex_png(tex.get('wavenormals')),
                'factors': {'baseColorFactor': [float(wc.get(k, 0.0)) for k in 'xyz'] + [1.0], 'metallicFactor': 0.0,
                            'roughnessFactor': float(u.get('RoughnessMinimum', 0.1) or 0.1)},
                'note': {'water': 'baseColor = WaterColor_Sediment, roughness = RoughnessMinimum'}}
    if not has_base and tex.get('rmao_channel_01'):
        sib = tex['rmao_channel_01'].replace('_rmao.', '_a.')
        png = tex_png(sib) if sib != tex['rmao_channel_01'] else None
        if png: return {'base': png, 'note': {'inferred_base': sib}}
    return None


def tex_png(asset_path):
    """'/data/.../x.png.import' -> exported PNG path under TEXDIR (or None)."""
    if not TEXDIR[0] or not asset_path or not asset_path.endswith('.import'): return None
    import texture_export
    p = texture_export.out_base_for(os.path.join(EXTRACTED[0], asset_path.lstrip('/')), EXTRACTED[0], TEXDIR[0]) + '.png'
    return p if os.path.exists(p) else None

def orm_png(rmao_png):
    """RMAO (R=roughness, G=metal, B=AO) -> glTF ORM (R=AO, G=roughness, B=metal), cached next to the source."""
    out = rmao_png[:-4] + '.orm.png'
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(rmao_png):
        from PIL import Image
        a = np.asarray(Image.open(rmao_png).convert('RGB'))
        tmp = out + '.%d.part' % os.getpid()
        Image.fromarray(np.ascontiguousarray(a[..., [2, 0, 1]]), 'RGB').save(tmp, format='PNG', compress_level=6)
        os.replace(tmp, out)
    return out

def axes(v): return np.array(v['axes'], dtype=np.float64)

def decode_drawcall(m, dc, raw):
    fmt = FORMATS.get(dc['format'])
    if fmt is None: raise ValueError('unsupported vertex format ' + dc['format'])
    so = dc['vertex_data_stream_offsets']; n = dc['vertex_count']; ic = dc['index_count']
    names = [s for ch in fmt for s in STREAM[ch]]
    isz = so[1] - so[0]
    iw = 4 if isz >= 4 * ic else 2
    idx = np.frombuffer(raw, '<u4' if iw == 4 else '<u2', ic, so[0]).astype(np.uint32)
    out = {'indices': idx}
    for k, nm in enumerate(names):
        a, b = so[1 + k], (so[2 + k] if 2 + k < len(so) else len(raw))
        if b - a < STRIDE[nm] * n: raise ValueError('stream %s too small (%d < %d)' % (nm, b - a, STRIDE[nm] * n))
        seg = raw[a:a + STRIDE[nm] * n]
        if nm == 'P':
            p = np.frombuffer(seg, '<i2').reshape(n, 4).astype(np.float64) / 32767.0
            out['POSITION'] = (p[:, :3] * axes(m['quantization_scale']) + axes(m['quantization_offset'])).astype(np.float32)
            out['_hand'] = np.where(p[:, 3] < 0, 1.0, -1.0).astype(np.float32)   # glTF w = -stored sign
        elif nm == 'C':
            out['COLOR'] = np.frombuffer(seg, 'u1').reshape(n, 4)
        elif nm == 'T':
            t = np.frombuffer(seg, '<i2').reshape(n, 4).astype(np.float64) / 32767.0
            s, o = axes(m['uv_quantization_scale']), axes(m['uv_quantization_offset'])
            out['TEXCOORD_0'] = (t[:, :2] * s + o).astype(np.float32)
            uv1 = (t[:, 2:] * s + o).astype(np.float32)
            if np.ptp(uv1, axis=0).max() > 1e-6: out['TEXCOORD_1'] = uv1
        elif nm == 'N':
            h = np.frombuffer(seg, '<f2').reshape(n, 4).astype(np.float32)
            out['NORMAL'] = oct_decode(h[:, :2])
            out['_tan'] = oct_decode(h[:, 2:])
        elif nm == 'W':
            out['WEIGHTS_0'] = np.frombuffer(seg, 'u1').reshape(n, 4)
        elif nm == 'J':
            out['JOINTS_0'] = np.frombuffer(seg, 'u1').reshape(n, 4)
    if '_tan' in out:
        out['TANGENT'] = np.concatenate([out.pop('_tan'), out['_hand'][:, None]], 1).astype(np.float32)
    out.pop('_hand', None)
    # blendshapes (format *_bpn): per shape [position delta snorm16x4 (same quantization incl. offset),
    #                                        morphed normal/tangent half4 octahedral (absolute)]
    out['morphs'] = {}
    for bs in dc.get('blendshapes') or []:
        pa, na = bs['vertex_data_stream_offsets']
        dp = np.frombuffer(raw, '<i2', 4 * n, pa).reshape(n, 4).astype(np.float64) / 32767.0
        t = {'POSITION': (dp[:, :3] * axes(m['quantization_scale']) + axes(m['quantization_offset'])).astype(np.float32)}
        if 'NORMAL' in out:
            h = np.frombuffer(raw, '<f2', 4 * n, na).reshape(n, 4).astype(np.float32)
            t['NORMAL'] = oct_decode(h[:, :2]) - out['NORMAL']
            if 'TANGENT' in out: t['TANGENT'] = oct_decode(h[:, 2:]) - out['TANGENT'][:, :3]
        out['morphs'][bs['model_blendshape_index']] = t
    return out

def slot_name(n):
    """Material slot name: a string (Star Fox) or a NUL-padded char array (Home Circuit)."""
    if isinstance(n, list): return bytes(x for x in n if isinstance(x, int)).split(b'\0')[0].decode('utf-8', 'replace')
    return n

def hc_raw(img, dec, dc):
    """Home Circuit draw call vertex/index data: buffer_versions[10] (nvn) -> _vrender_nvn_buffer_t in segment gpu-nvn."""
    ref = dc['data_buffer']['data']['buffer_versions'][10]
    gb = next(b for n, b in img.segs if n == 'gpu-nvn')
    o = dec.decode_obj(gb, ref['$ptr'], vbin.T.by_name('_vrender_nvn_buffer_t'), 0)
    b, so = o['buffer']['seg_off']
    return img.d[b + so:b + so + o['buffer']['size']]

def decode_drawcall_hc(m, dc, raw):
    """Mario Kart Live: Home Circuit pctns / pctn draw call. vertex_data_stream_offsets[9]: indices, P snorm16x4
    (quantized like Star Fox; w = tangent handedness), C rgba8, UV half4 (uv0 xy, uv1 zw), half4 (uv2/uv3, usually
    constant, not exported), normal half2 and tangent half2 (octahedral, [0,1]), W u8x4 (sum 255), J u8x4. pctn has
    no W/J (their offsets equal the end)."""
    so = dc['vertex_data_stream_offsets']; n = dc['vertex_count']; ic = dc['index_count']
    isz = so[1] - so[0]
    iw = 4 if isz >= 4 * ic else 2
    out = {'indices': np.frombuffer(raw, '<u4' if iw == 4 else '<u2', ic, so[0]).astype(np.uint32), 'morphs': {}}
    p = np.frombuffer(raw, '<i2', n * 4, so[1]).reshape(n, 4).astype(np.float64) / 32767.0
    out['POSITION'] = (p[:, :3] * axes(m['quantization_scale']) + axes(m['quantization_offset'])).astype(np.float32)
    hand = np.where(p[:, 3] < 0, 1.0, -1.0).astype(np.float32)
    out['COLOR'] = np.frombuffer(raw, 'u1', n * 4, so[2]).reshape(n, 4)
    t = np.frombuffer(raw, '<f2', n * 4, so[3]).reshape(n, 4).astype(np.float32)
    out['TEXCOORD_0'] = np.ascontiguousarray(t[:, :2])
    if np.ptp(t[:, 2:], axis=0).max() > 1e-6: out['TEXCOORD_1'] = np.ascontiguousarray(t[:, 2:])
    out['NORMAL'] = oct_decode(np.frombuffer(raw, '<f2', n * 2, so[5]).reshape(n, 2).astype(np.float32))
    tan = oct_decode(np.frombuffer(raw, '<f2', n * 2, so[6]).reshape(n, 2).astype(np.float32))
    out['TANGENT'] = np.concatenate([tan, hand[:, None]], 1).astype(np.float32)
    if so[8] > so[7] and len(raw) >= so[8] + 4 * n:
        out['WEIGHTS_0'] = np.frombuffer(raw, 'u1', n * 4, so[7]).reshape(n, 4)
        out['JOINTS_0'] = np.frombuffer(raw, 'u1', n * 4, so[8]).reshape(n, 4)
    return out

def glass_factor(uniforms, current):
    """baseColorFactor for a blended material without a colour texture (windshields, windows, visors): the shader's own
    colour and opacity uniforms, else the current colour, mostly clear."""
    u = uniforms or {}
    col = next((u[k] for k in ('albedo', 'color', 'Color', 'tint') if isinstance(u.get(k), dict)), None)
    op = next((u[k] for k in ('opacity', 'Opacity', 'alpha') if isinstance(u.get(k), (int, float))), None)
    rgb = [float(col.get(k, 0.0)) for k in 'xyz'] if col else list(current[:3])
    return rgb + [min(1.0, max(0.05, float(op))) if op is not None else min(current[3], 0.25)]


def cinematic_lod(lods, dcs):
    """The LOD level holding a cinematic version, or None. A few models (every Arwing, the Great Fox parts) store a far
    more detailed mesh at their top LOD level (opening canopy, glass, seat, dash...), which the engine switches to in
    cinematics (force_lod_cinematic); LOD 0 is the gameplay mesh."""
    verts = {}
    for i, dc in enumerate(dcs): verts[lods[i]] = verts.get(lods[i], 0) + dc['vertex_count']
    top, low = max(verts), min(verts)
    return top if top != low and verts[top] > 1.5 * verts[low] else None


def export(imp_path, out_path, all_lods=False, extracted=None, pick=None):
    img, dec, res = vbin.decode_file(imp_path)
    models = [r['value'] for r in res if r['value'] and r['value'].get('$type') == '_vrender_model_t']
    if not models: return 'skip', 'not a render model'
    m = models[0]
    stem = imp_path[:-len('.import')]
    dcs = m['draw_calls']
    lodb = m.get('dc_source_lod_levels')
    if isinstance(lodb, dict) and '$bytes' in lodb:
        b, o, n = lodb['$bytes']; lods = list(img.d[b + o:b + o + n])
    elif 'dc_source_lod_levels' not in m and all('source_lod_level' in dc for dc in dcs):
        lods = [max(0, int(dc['source_lod_level'])) for dc in dcs]      # Home Circuit
    else:
        lods = [0] * len(dcs)
    if len(lods) != len(dcs): lods = [0] * len(dcs)
    G = Glb(); g = G.g
    root = G.node(name=os.path.basename(stem), rotation=[-0.70710678, 0, 0, 0.70710678])
    g['scenes'][0]['nodes'].append(root)
    # materials: slot names from the mesh; real materials from the .model asset(s) that use this mesh
    slots = {s['slot']: slot_name(s['name']) for s in m['material_slots']}
    slot_ref = {s['slot']: (s['material'] or {}).get('$ref', '') for s in m['material_slots']}
    slot_hash = {s['slot']: s.get('name_hash') for s in m['material_slots']}
    links = LINKS.get(img.exports[0], []) if img.exports else []
    links = sorted(links, key=lambda l: (os.path.basename(l[0]).split('.')[0] not in os.path.basename(stem), l[0]))
    if links: g['scenes'][0]['extras'] = {'model_assets': [l[0] for l in links], 'mesh_guid': img.exports[0]}
    mat_index = {}; furcard = {}; furshell = {}; layer_mats = {}
    def material(slot):
        if slot not in mat_index:
            mat = {'name': slots.get(slot, 'slot_%d' % slot),
                   'pbrMetallicRoughness': {'baseColorFactor': [0.8, 0.8, 0.8, 1], 'metallicFactor': 0,
                                            'roughnessFactor': 0.7}}
            extras = {}
            # the engine matches overrides by name hash; .model slot numbers can be stale (e.g. sk_andrew)
            ov = None
            if links:
                ov = links[0][1].get(('hash', slot_hash.get(slot))) or next(
                    (e for k, e in links[0][1].items() if not isinstance(k, tuple) and e.get('name') == slots.get(slot)), None)
            if ov and extracted:
                extras = material_info(extracted, ov['material_guid']); extras['model_asset'] = links[0][0]
            elif slot_ref.get(slot, '').startswith('import:') and extracted:
                extras = material_info(extracted, slot_ref[slot][7:])
            if extras.get('cull_mode') == 'k_vgpu_cull_mode_none': mat['doubleSided'] = True
            rt = extras.get('render_type', '')
            if 'blend' in rt or 'transparent' in rt:
                mat['alphaMode'] = 'BLEND'
                if not extras.get('textures'):   # untextured blended = glass (lenses, visors): tinted, mostly clear
                    t = extras.get('glass_tint') or [0.8, 0.8, 0.8]
                    mat['pbrMetallicRoughness'].update({'baseColorFactor': [float(x) for x in t] + [0.25], 'roughnessFactor': 0.05})
            elif any(k in rt for k in ('mask', 'cutout', 'alpha_test', 'clip')): mat['alphaMode'] = 'MASK'
            tex = {k.lower().lstrip('_'): v for k, v in (extras.get('textures') or {}).items()}
            lens = LENS_SGS.get(os.path.basename(extras.get('shader_graph') or ''))
            if lens:
                mk, sk, nk, scale_key = lens
                mask = tex_png(tex.get(mk.lstrip('_'))); scan = tex_png(tex.get(sk.lstrip('_')))
                nr = tex_png(tex.get(nk.lstrip('_'))) if nk else None
                if mask:
                    b, e, n, o = lens_bake(mask, scan, nr, extras.get('uniforms') or {}, scale_key)
                    pbr = mat['pbrMetallicRoughness']
                    mat['alphaMode'] = 'BLEND'; mat['doubleSided'] = True
                    pbr.update({'baseColorFactor': [1, 1, 1, 1], 'baseTextureTmp': b, 'metallicFactor': 0.0,
                                'roughnessFactor': 1.0 if o else 0.3})
                    mat['emissiveTmp'] = e
                    if n: mat['normalTmp'] = n
                    if o: mat['ormTmp'] = o
                    mat['_keep_factors'] = True
                    extras['lens_bake'] = 'emissive = shader colour, alpha = saturate(strength) (see LENS_SGS)'
                    mat['extras'] = extras
                    g['materials'].append(mat); mat_index[slot] = len(g['materials']) - 1
                    return mat_index[slot]
            def pick(role): return pick_tex(tex, role)
            if os.path.basename(extras.get('shader_graph') or '') in FURCARD_SGS:
                # cards: strand alpha atlas on UV0 (_VAHAlpha), fur colour atlas on UV1 (_BaseColor).
                # glTF can't mix UV sets in one channel: colour is baked per vertex (COLOR_0), texture = strand cutout.
                vah = tex_png(tex.get('vahalpha')); base = tex_png(tex.get('basecolor'))
                if vah:
                    mat['pbrMetallicRoughness']['baseTextureTmp'] = strand_cutout_png(vah)
                    clip = (extras.get('uniforms') or {}).get('AlphaClip', 0.5)
                    mat['alphaMode'] = 'MASK'; mat['alphaCutoff'] = card_cutoff(clip if isinstance(clip, (int, float)) else 0.5)
                    mat['doubleSided'] = True
                    furcard[slot] = base
                    mat['extras'] = extras
                    g['materials'].append(mat); mat_index[slot] = len(g['materials']) - 1
                    return mat_index[slot]
            if os.path.basename(extras.get('shader_graph') or '').startswith('fur_vertex_color'):
                # shell fur: exact port of the game's strand shader (see shell_fur.py); layers get MASK materials
                alb = tex_png(tex.get('albedo')); hgt = tex_png(tex.get('height_texture'))
                if alb and hgt and FUR[0]:
                    fp = shell_fur.params(extracted, extras)
                    furshell[slot] = dict(params=fp, height=hgt, dir=tex_png(tex.get('fur_direction_map')),
                                          tex=shell_fur.fur_texture(alb, hgt, fp['strand_density'], fp['thickness'],
                                                                    os.path.dirname(alb)))
                    extras['shell_fur'] = fp
            for role in ('base', 'normal', 'rmao', 'emissive'):
                png = pick(role)
                if not png: continue
                if role == 'base':
                    mat['pbrMetallicRoughness']['baseTextureTmp'] = png
                elif role == 'normal': mat['normalTmp'] = png
                elif role == 'rmao':
                    try: mat['ormTmp'] = orm_png(png)
                    except Exception: pass
                elif role == 'emissive': mat['emissiveTmp'] = png
            sp = special_material(extras, tex, has_base=bool(mat['pbrMetallicRoughness'].get('baseTextureTmp')))
            if sp:
                pbr = mat['pbrMetallicRoughness']
                if sp.get('no_base'): pbr.pop('baseTextureTmp', None)
                if sp.get('no_orm'): mat.pop('ormTmp', None)
                if sp.get('base'): pbr['baseTextureTmp'] = sp['base']
                if sp.get('normal'): mat['normalTmp'] = sp['normal']
                if sp.get('factors'): pbr.update(sp['factors']); mat['_keep_factors'] = True
                if sp.get('base_factor'): pbr['baseColorFactor'] = sp['base_factor']; mat['_keep_base'] = True   # tint only
                if sp.get('emissive_factor') is not None: mat['_emissive_factor'] = sp['emissive_factor']
                if sp.get('base_xf'): mat['_base_xf'] = sp['base_xf']
                if sp.get('base_clamp'): mat['_base_clamp'] = True
                extras.update(sp.get('note', {}))
            if slot in furshell:
                mat['pbrMetallicRoughness']['baseTextureTmp'] = furshell[slot]['tex']
                mat['doubleSided'] = True
            if extras: mat['extras'] = extras
            g['materials'].append(mat)
            mat_index[slot] = len(g['materials']) - 1
        return mat_index[slot]
    card_mats = {}
    def card_material(slot, k, color):
        """Fur-card colour cluster: white strand cutout x baseColorFactor (works without vertex-colour support)."""
        if (slot, k) not in card_mats:
            base = g['materials'][material(slot)]
            mat = json.loads(json.dumps(base))
            mat['name'] = '%s_c%02d' % (base['name'], k)
            cut = mat['pbrMetallicRoughness'].get('baseTextureTmp')
            if cut and not FUR_FACTORS[0]:   # colour baked into the texture (Preview/USD conversion drops baseColorFactor with a texture)
                mat['pbrMetallicRoughness']['baseTextureTmp'] = tinted_cutout_png(cut, color)
                mat['pbrMetallicRoughness']['baseColorFactor'] = [1.0, 1.0, 1.0, 1.0]
            else:
                mat['pbrMetallicRoughness']['baseColorFactor'] = [float(x) for x in color] + [1.0]
            mat['pbrMetallicRoughness']['metallicFactor'] = 0.0
            mat['extras_color'] = [float(x) for x in color]
            mat['extras'] = {'card_of': base['name'], 'color_linear': mat.pop('extras_color')}; mat['_keep_factors'] = True
            g['materials'].append(mat); card_mats[(slot, k)] = len(g['materials']) - 1
        return card_mats[(slot, k)]
    def layer_material(slot, h):
        """Per-shell copy of a fur material: MASK with alphaCutoff = h (the shader's discard test)."""
        key = (slot, round(float(h), 6))
        if key not in layer_mats:
            base = g['materials'][material(slot)]
            mat = json.loads(json.dumps(base))
            mat['name'] = '%s_shell%03d' % (base['name'], int(round(h * 255)))
            if h <= 0.01: mat['alphaMode'] = 'OPAQUE'; mat.pop('alphaCutoff', None)
            else: mat['alphaMode'] = 'MASK'; mat['alphaCutoff'] = float(h)
            pbr = mat['pbrMetallicRoughness']; pbr['metallicFactor'] = 0.0
            if not FUR_FACTORS[0]:
                pbr['roughnessFactor'] = 0.85
                mat.pop('ormTmp', None)   # no metal/roughness texture on fur: converters may ignore metallicFactor
            ao = shell_fur.shell_ao(furshell[slot]['params'], float(h)) if slot in furshell else 1.0
            pbr['baseColorFactor'] = [ao, ao, ao, 1.0]; mat['_keep_factors'] = True
            mat.pop('extras', None); mat['extras'] = {'shell_of': base['name'], 'shell_height': float(h)}
            g['materials'].append(mat); layer_mats[key] = len(g['materials']) - 1
        return layer_mats[key]
    # skeleton
    skin = None; bones = None
    sk = m.get('skeleton_data')
    if sk and sk.get('data') and 'seg_off' in sk['data']:
        b, o = sk['data']['seg_off']
        blob = img.d[b + o:b + o + sk['data']['size']]
        gi = granny_skel.parse(blob)
        if gi['skeletons'] and gi['skeletons'][0]['bones']:
            bones = gi['skeletons'][0]['bones']
            jn = []
            for bi, bo in enumerate(bones):
                ss = bo['scale_shear']
                node = {'name': bo['name'] or 'bone_%d' % bi}
                if bo['flags'] & 1: node['translation'] = [float(x) for x in bo['pos']]
                if bo['flags'] & 2: node['rotation'] = [float(x) for x in bo['quat']]
                if bo['flags'] & 4:
                    if np.allclose(ss, np.diag(np.diag(ss)), atol=1e-6): node['scale'] = [float(x) for x in np.diag(ss)]
                    else:   # shear: bake into a matrix
                        x, y, z, w = bo['quat']
                        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
                        L = np.eye(4); L[:3, :3] = R @ ss; L[:3, 3] = bo['pos']
                        for k in ('translation', 'rotation'): node.pop(k, None)
                        node['matrix'] = [float(x) for x in L.flatten('F')]
                jn.append(G.node(**node))
            for bi, bo in enumerate(bones):
                if bo['parent'] >= 0: g['nodes'][jn[bo['parent']]].setdefault('children', []).append(jn[bi])
                else: g['nodes'][root].setdefault('children', []).append(jn[bi])
            ibm = np.stack([bo['inv_world'] for bo in bones]).astype(np.float32).reshape(-1, 16)  # already column-major
            g['skins'] = [{'name': gi['models'][0]['name'] if gi['models'] else 'skeleton', 'joints': jn,
                           'inverseBindMatrices': G.acc(ibm, 'MAT4', target=None),
                           'skeleton': jn[[i for i, bo in enumerate(bones) if bo['parent'] < 0][0]]}]
            skin = 0
    wanted = [pick] if pick is not None else sorted(set(lods)) if all_lods else [min(lods)]
    shape_names = [b['name'] for b in (m.get('blendshapes') or [])]
    stats = {'draw_calls': 0, 'verts': 0, 'tris': 0}
    for lod in wanted:
        prims = []
        for i, dc in enumerate(dcs):
            if lods[i] != lod: continue
            mi0 = material(dc['material_slot_index'])
            if mi0 is not None and (g['materials'][mi0].get('extras') or {}).get('render_type') == 'k_vrender_material_type_disabled':
                stats['disabled'] = stats.get('disabled', 0) + 1   # engine never draws these (e.g. disabled.material_instance)
                continue
            if img.version == 1:                  # Home Circuit: the vertex data is in the image's gpu-nvn segment
                v = decode_drawcall_hc(m, dc, hc_raw(img, dec, dc))
            else:
                raw_path = '%s.%d.nvn_gen2.raw' % (stem, i)
                if not os.path.exists(raw_path): raise FileNotFoundError(raw_path)
                raw = open(raw_path, 'rb').read()
                v = decode_drawcall(m, dc, raw)
            fs = furshell.get(dc['material_slot_index']) if material(dc['material_slot_index']) is not None else None
            shell_h = None
            if fs and 'COLOR' in v and 'NORMAL' in v and 'TEXCOORD_0' in v:
                v['POSITION'], shell_h, v['TEXCOORD_0'] = shell_fur.extrude(v, fs['params'], fs['height'], fs['dir'])
            attrs = {'POSITION': G.acc(v['POSITION'], 'VEC3', minmax=True)}
            if 'NORMAL' in v: attrs['NORMAL'] = G.acc(v['NORMAL'], 'VEC3')
            if 'TANGENT' in v: attrs['TANGENT'] = G.acc(v['TANGENT'], 'VEC4')
            for t in ('TEXCOORD_0', 'TEXCOORD_1'):
                if t in v: attrs[t] = G.acc(v[t], 'VEC2')
            if 'COLOR' in v:   # engine data channel (masks/AO); exported as a custom attribute, not COLOR_0
                attrs['_COLOR'] = G.acc(v['COLOR'], 'VEC4', normalized=True)
            mi = material(dc['material_slot_index'])
            card_col = None
            if dc['material_slot_index'] in furcard:
                uv1 = v.get('TEXCOORD_1', v.get('TEXCOORD_0'))
                base = furcard[dc['material_slot_index']]
                card_col = sample_png(base, uv1) if base else np.full((len(uv1), 3), 0.5, np.float32)
            if skin is not None and 'JOINTS_0' in v:
                w = v['WEIGHTS_0'].astype(np.float32); s = w.sum(1, keepdims=True); s[s == 0] = 1
                j = v['JOINTS_0'].copy(); w = w / s
                j[w == 0] = 0
                attrs['JOINTS_0'] = G.acc(j, 'VEC4'); attrs['WEIGHTS_0'] = G.acc(w.astype(np.float32), 'VEC4')
            prim_targets = None
            if shape_names:
                prim_targets = []
                for k in range(len(shape_names)):
                    t = v['morphs'].get(k)
                    tt = {}
                    for an, typ in (('POSITION', 'VEC3'), ('NORMAL', 'VEC3'), ('TANGENT', 'VEC3')):
                        if an == 'POSITION' or an in attrs:
                            if t is not None and an in t:
                                tt[an] = G.acc(t[an], typ, minmax=(an == 'POSITION'))
                            else:   # zero target: accessor without bufferView is all zeros
                                g['accessors'].append({'componentType': 5126, 'count': int(len(v['POSITION'])),
                                                       'type': typ, **({'min': [0, 0, 0], 'max': [0, 0, 0]} if an == 'POSITION' else {})})
                                tt[an] = len(g['accessors']) - 1
                    prim_targets.append(tt)
            mode = {'k_vgpu_primitive_triangle_list': 4, 'k_vgpu_primitive_triangle_strip': 5,
                    'k_vgpu_primitive_line_list': 1, 'k_vgpu_primitive_point_list': 0}.get(dc['primitive_type'], 4)
            idx = v['indices']
            slot_i = dc['material_slot_index']
            if shell_h is not None and mode == 4:
                tri = idx.reshape(-1, 3); th = shell_h[tri[:, 0]]
                groups = [(layer_material(slot_i, hv), tri[th == hv].reshape(-1)) for hv in np.unique(th)]
            elif card_col is not None and mode == 4 and len(idx) >= 3:
                # per-triangle fur colour (sampled on UV1), clustered into a few flat-colour materials
                tri = idx.reshape(-1, 3); tc = card_col[tri].mean(1)
                lab, centers = shell_fur.kmeans_colors(tc.astype(np.float64), k=24 if FUR_FACTORS[0] else 12)
                groups = [(card_material(slot_i, k, centers[k]), tri[lab == k].reshape(-1)) for k in np.unique(lab)]
            else:
                groups = [(material(slot_i), idx)]
            for mi_, gi in groups:
                prims.append({'attributes': attrs,
                              'indices': G.acc(gi if gi.max(initial=0) > 65535 else gi.astype(np.uint16), 'SCALAR', target=34963),
                              'material': mi_, 'mode': mode})
                if prim_targets: prims[-1]['targets'] = prim_targets
            stats['draw_calls'] += 1; stats['verts'] += dc['vertex_count']; stats['tris'] += dc['index_count'] // 3
        if not prims: continue
        g['meshes'].append({'name': '%s_lod%d' % (os.path.basename(stem), lod), 'primitives': prims})
        if shape_names:
            g['meshes'][-1]['weights'] = [0.0] * len(shape_names)
            g['meshes'][-1]['extras'] = {'targetNames': shape_names}
        mn = {'name': '%s_lod%d' % (os.path.basename(stem), lod), 'mesh': len(g['meshes']) - 1}
        if skin is not None: mn['skin'] = skin
        g['nodes'][root].setdefault('children', []).append(G.node(**mn))
    if not g['meshes']:
        if stats.get('disabled'): return 'skip', 'only disabled materials (never drawn in-game)'
        return 'skip', 'no draw calls'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img_index = {}
    def texref(png):
        if png not in img_index:
            g.setdefault('images', []).append({'uri': os.path.relpath(png, os.path.dirname(out_path)).replace(os.sep, '/'),
                                               'name': os.path.basename(png)})
            g.setdefault('textures', []).append({'source': len(g['images']) - 1})
            img_index[png] = len(g['textures']) - 1
        return {'index': img_index[png]}
    for mat in g['materials']:
        pbr = mat['pbrMetallicRoughness']
        b = pbr.pop('baseTextureTmp', None)
        keep = mat.pop('_keep_factors', False)   # card colours / shell AO / no-metal set deliberately
        keepb = mat.pop('_keep_base', False)     # shader tint (main*.shader_graph color x MainValue)
        xf = mat.pop('_base_xf', None); clamp = mat.pop('_base_clamp', False)
        if b:
            pbr['baseColorTexture'] = texref(b)
            if clamp:                             # same image, clamp-to-edge sampler
                g.setdefault('samplers', []).append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071})
                g['textures'].append({'source': g['textures'][pbr['baseColorTexture']['index']]['source'], 'sampler': len(g['samplers']) - 1})
                pbr['baseColorTexture'] = {'index': len(g['textures']) - 1}
            if xf:
                pbr['baseColorTexture']['extensions'] = {'KHR_texture_transform': xf}
                if 'KHR_texture_transform' not in g.setdefault('extensionsUsed', []): g['extensionsUsed'].append('KHR_texture_transform')
            if not keep and not keepb: pbr['baseColorFactor'] = [1, 1, 1, 1]
        elif mat.get('alphaMode') == 'BLEND' and not keep:
            pbr['baseColorFactor'] = glass_factor((mat.get('extras') or {}).get('uniforms'), pbr['baseColorFactor'])
        n = mat.pop('normalTmp', None)
        if n: mat['normalTexture'] = texref(n)
        o = mat.pop('ormTmp', None)
        if o:
            pbr['metallicRoughnessTexture'] = texref(o); pbr['roughnessFactor'] = 1
            if not keep: pbr['metallicFactor'] = 1
            mat['occlusionTexture'] = texref(o)
        e = mat.pop('emissiveTmp', None)
        ef = mat.pop('_emissive_factor', None)
        if e: mat['emissiveTexture'] = texref(e); mat['emissiveFactor'] = [float(x) for x in ef] if ef is not None else [1, 1, 1]
    G.write(out_path)
    cin = cinematic_lod(lods, dcs) if pick is None and not all_lods else None
    if cin is not None:                       # also <name>.cin.glb: the cinematic version (cinematic_export.py uses it)
        export(imp_path, out_path[:-len('.glb')] + '.cin.glb', extracted=extracted, pick=cin)
        stats['cinematic_lod'] = cin
    return 'ok', '%s bones=%s %s' % (out_path, len(bones) if bones else 0, stats)

def init(ext, texdir=None, fur=True, fur_factors=True):
    TEXDIR[0] = texdir; EXTRACTED[0] = ext; FUR[0] = fur; FUR_FACTORS[0] = fur_factors
    vbin.T.use_for(ext)
    gp = os.path.join(ext, '..', 'work', 'guid_index.json')      # the game's own index, beside its extracted/ folder
    if not os.path.exists(gp): gp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'guid_index.json')
    GUIDS.update(json.load(open(gp)))
    build_links(ext)

def job(args):
    imp, out, lods, force, ext = args
    if not force and os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(imp): return 'exists', out
    try:
        return export(imp, out, lods, ext)
    except Exception as e:
        return 'fail', '%s: %s %s' % (imp, type(e).__name__, str(e)[:200])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('extracted'); ap.add_argument('out')
    ap.add_argument('--filter'); ap.add_argument('--list', help='file of output paths relative to out (e.g. data/.../x.fbx.glb): export only these')
    ap.add_argument('--lods', action='store_true', help='export every LOD as its own mesh')
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4); ap.add_argument('--force', action='store_true')
    ap.add_argument('--textures', help='texture_export.py output dir; materials then reference its PNGs')
    ap.add_argument('--no-fur', action='store_true', help="don't bake shell fur (needs --textures)")
    ap.add_argument('--fur-baked-colors', action='store_true',
                    help='bake fur-card colours into tinted textures (for viewers that ignore baseColorFactor)')
    a = ap.parse_args()
    vbin.T.use_for(a.extracted)
    only = {l.strip() for l in open(a.list) if l.strip()} if a.list else None
    jobs = []
    for dp, dn, fn in os.walk(os.path.join(a.extracted, 'data')):
        for f in fn:
            if f.endswith(('.gr2.import', '.fbx.import')) and not f.startswith('._'):
                p = os.path.join(dp, f)
                if a.filter and a.filter not in p: continue
                rel = os.path.relpath(p, a.extracted)[:-len('.import')]
                if only is not None and rel + '.glb' not in only: continue
                jobs.append((p, os.path.join(a.out, rel + '.glb'), a.lods, a.force, a.extracted))
    jobs.sort()
    stats = {}; fails = []
    with ProcessPoolExecutor(a.j, initializer=init, initargs=(a.extracted, os.path.abspath(a.textures) if a.textures else None, not a.no_fur, not a.fur_baked_colors)) as ex:
        for i, ((st, msg), jb) in enumerate(zip(ex.map(job, jobs, chunksize=8), jobs), 1):
            stats[st] = stats.get(st, 0) + 1
            if st == 'fail': fails.append(msg)
            if st == 'skip' and msg.startswith('only disabled'):
                stats['skip_disabled'] = stats.get('skip_disabled', 0) + 1
                print('skip', os.path.relpath(jb[0], a.extracted), '-', msg)
            elif len(jobs) < 20 and st != 'skip': print(st, msg)
            if i % 1000 == 0: print(i, len(jobs), stats, flush=True)
    print('done', stats)
    if fails:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, '_failures.txt'), 'w').write('\n'.join(fails) + '\n')
        print('failures ->', os.path.join(a.out, '_failures.txt'))
        for f in fails[:10]: print('  ', f)
