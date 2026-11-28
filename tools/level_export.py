#!/usr/bin/env python3
"""Export veclipse levels (*.level) as glTF scenes: every placed model, with the level's entity hierarchy.

A .level is JSON: entities {name, guid, disabled?, components[], children[]}. The components used here:
  transform (vtable ...4ceb-d2a532c085ba)  position / rotation (quaternion xyzw) / scale; omitted = identity
  any component with `_model`             a .model asset (-> mesh GUID -> models_out glb), plus optional
                                          pivot_position / pivot_rotation / pivot_scale, `visible`,
                                          material_slot_overrides [{slot_name, material_instance}]
  prefab (prefab.vscript)                 `level`: another .level instanced under this entity, with
                                          prefab_overrides [{component: {guid}, field_name, value_storage}]
Disabled entities and models with visible = false are skipped (--hidden keeps the latter).

Each output .glb holds every distinct model once (meshes, materials, skins copied from models_out) and one node per
placement. Materials follow the instance's .model asset and slot overrides, so recoloured copies of a mesh get their
own materials. Textures stay in textures_out, referenced by relative path. Engine space is Z-up; a root node rotates
the scene to glTF's Y-up.

By default the levels the game loads directly (those with a .level.package) are exported, except asset preload
lists (*prewarm*, *preload*, *super_package*, *super_level*). Pass level paths or --filter to choose others.

usage: python -I tools/level_export.py extracted models_out textures_out levels_out [level ...] [--filter S]
                                       [--hidden] [-j N] [--force]
"""
import argparse, csv, json, math, os, sys
from urllib.parse import quote, unquote
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anim_export import read_glb, write_glb

TRANSFORM = '00000001-0000-0000-4ceb-d2a532c085ba'
TRANSFORM_HC = '00000001-00000000-d2a5eb4c-32c085ba'    # the same type hash in Mario Kart Live: Home Circuit's GUID format
TRANSFORMS = (TRANSFORM, TRANSFORM_HC)
PREFAB = '/data/game/scripts/prefab.vscript.import'
SKIP_WORDS = ('prewarm', 'preload', 'super_package', 'super_level')
MAX_DEPTH = 24

G = {}            # guid -> asset path
EXT = [None]; MODELS = [None]; TEX = [None]
_levels = {}; _models = {}; _glbs = {}


# ---- small helpers --------------------------------------------------------------------------------------------------
def _json(path):
    try: return json.load(open(path, encoding='utf-8'))
    except Exception: return None

def level_json(path):
    if path not in _levels: _levels[path] = _json(os.path.join(EXT[0], path.lstrip('/')))
    return _levels[path]

def model_asset(guid):
    """.model GUID -> (asset path, mesh GUID, {slot name: material GUID}) or None."""
    if guid not in _models:
        p = G.get(guid); r = None
        if p and p.endswith('.model'):
            j = _json(os.path.join(EXT[0], p.lstrip('/')))
            for o in (j or {}).get('segments', [{}])[0].get('exported_objects', []):
                if not o.get('model'):       # Home Circuit: {model, material_overrides} per entry of `lods`
                    o = next((l for l in o.get('lods') or [] if isinstance(l, dict) and l.get('model')), o)
                if o.get('model'):
                    r = (p, o['model'], {mo.get('name'): mo.get('material') for mo in o.get('material_overrides', [])})
                    break
        _models[guid] = r
    return _models[guid]

def mesh_glb(mesh_guid):
    p = G.get(mesh_guid)
    if not p or not p.endswith('.import'): return None
    q = os.path.join(MODELS[0], p.lstrip('/')[:-len('.import')] + '.glb')
    return q if os.path.exists(q) else None

def vec(d, keys, default):
    d = d or {}
    return [float(d.get(k, default)) for k in keys]

def quat(d):
    if not d: return [0.0, 0.0, 0.0, 1.0]
    x, y, z = vec(d, 'xyz', 0.0)
    w = float(d['w']) if 'w' in d else math.sqrt(max(0.0, 1.0 - (x * x + y * y + z * z)))
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return [x / n, y / n, z / n, w / n]

def trs(t, r, s):
    x, y, z, w = r
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4); M[:3, :3] = R * np.array(s)[None, :]; M[:3, 3] = t
    return M

def ov_value(vs):
    t = (vs or {}).get('type', '')
    if t == 'k_vm_type_bool': return bool(vs.get('bool_value', False))
    if t == 'k_vm_type_ref': return vs.get('handle')
    if t == 'k_vm_type_vec3': return {k: vs.get('vec3f_value', {}).get(k, 0.0) for k in 'xyz'}
    if t == 'k_vm_type_vec4': return dict(vs.get('vec4f_value', {}))
    if t == 'k_vm_type_readonly_list':
        return [x.get('handle') for x in vs.get('list_handle', []) if isinstance(x, dict)]
    for k in ('int_value', 'float_value', 'string_value'):
        if k in vs: return vs[k]
    return None


# ---- level traversal ------------------------------------------------------------------------------------------------
class Node:
    __slots__ = ('name', 'M', 'children', 'model', 'meta', 'guid')
    def __init__(self, name, M):
        self.name = name; self.M = M; self.children = []; self.model = None; self.meta = None; self.guid = None

def comp_fields(c, ovs):
    o = ovs.get(c.get('$guid'))
    if o: c = dict(c); c.update(o)
    return hc_fields(c)

HC_MODEL_FIELDS = {'initial_model': '_model', 'initial_pivot_position': 'pivot_position',
                   'initial_pivot_rotation': 'pivot_rotation', 'initial_pivot_scale': 'pivot_scale',
                   'initial_visible': 'visible'}
HC_TRANSFORM_FIELDS = {'initial_position': 'position', 'initial_rotation': 'rotation', 'initial_scale': 'scale'}

def hc_fields(c):
    """Mario Kart Live: Home Circuit spells component fields `initial_*`: model components (initial_model,
    initial_pivot_*, initial_visible, one slot override in initial_override_material_instance /
    initial_override_slot_name_string) and transforms (initial_position / rotation / scale). Renamed to the Star Fox
    names; Star Fox components (which never have these keys) come back unchanged."""
    if 'initial_model' in c and '_model' not in c:
        c = dict(c)
        for k, v in HC_MODEL_FIELDS.items():
            if k in c and v not in c: c[v] = c[k]
        names, mis = c.get('initial_override_slot_name_string'), c.get('initial_override_material_instance')
        if names and mis:                    # one slot, or parallel lists of slots and materials
            if not isinstance(names, list): names, mis = [names], [mis]
            c['material_slot_overrides'] = list(c.get('material_slot_overrides') or []) + [
                {'slot_name': n, 'material_instance': m} for n, m in zip(names, mis) if isinstance(n, str) and isinstance(m, str)]
    elif c.get('vtable') == TRANSFORM_HC and not any(k in c for k in HC_TRANSFORM_FIELDS.values()):
        c = dict(c)
        for k, v in HC_TRANSFORM_FIELDS.items():
            if k in c: c[v] = c[k]
    return c

def uniform_overrides(c):
    """A model component's per-placement material uniform overrides -> {slot: {uniform: value}}: parallel lists
    material_uniform_override_slot_names / _names / _values ({flt} / {vec2} / {vec3} / {vec4} / {int} / {bool}).
    E.g. Ending B Part 3's parked fighters: Emissive_Scale 20 / 100, or 0 (engines and lights off)."""
    sl, nm, vs = (c.get('material_uniform_override_' + k) or [] for k in ('slot_names', 'names', 'values'))
    out = {}
    for s_, n_, v in zip(sl, nm, vs):
        if not (isinstance(s_, str) and isinstance(n_, str) and isinstance(v, dict) and v): continue
        x = next(iter(v.values()))
        out.setdefault(s_, {})[n_] = x
    return out

def build_entity(e, ovs, stack, stats, hidden):
    if e.get('disabled'): return None
    comps = [comp_fields(c, ovs) for c in e.get('components') or [] if isinstance(c, dict)]
    tr = next((c for c in comps if c.get('vtable') in TRANSFORMS), {})
    M = trs(vec(tr.get('position'), 'xyz', 0.0), quat(tr.get('rotation')), vec(tr.get('scale'), 'xyz', 1.0))
    node = Node(e.get('name') or 'entity', M)
    node.guid = e.get('guid')    # cinematics destroy / show level entities by guid (cinematic_export env_destroys)
    for c in comps:
        if c.get('_model'):
            if c.get('visible') is False and not hidden: stats['hidden'] += 1; continue
            if c.get('enabled') is False: continue
            ma = model_asset(c['_model'])
            glb = mesh_glb(ma[1]) if ma else None
            if not glb:
                stats['missing'] += 1; stats['missing_paths'].add(G.get(c['_model']) or c['_model']); continue
            mats = dict(ma[2])
            for so in c.get('material_slot_overrides') or []:
                if isinstance(so, dict) and so.get('slot_name') and so.get('material_instance'):
                    mats[so['slot_name']] = so['material_instance']
            P = trs(vec(c.get('pivot_position'), 'xyz', 0.0), quat(c.get('pivot_rotation')),
                    vec(c.get('pivot_scale'), 'xyz', 1.0))
            m = Node(c.get('component_name') or os.path.basename(ma[0])[:-len('.model')], P)
            m.model = glb; m.meta = {'model_asset': ma[0], 'materials': mats, 'uniform_overrides': uniform_overrides(c)}
            node.children.append(m); stats['placed'] += 1
        elif G.get(c.get('vtable')) == PREFAB and not c.get('hide'):
            lp = G.get(c.get('level')) if c.get('level') else None
            if not lp: continue
            if lp in stack or len(stack) > MAX_DEPTH: stats['cycles'] += 1; continue
            sub = {}
            ovl = c.get('prefab_overrides')
            if ovl is None and isinstance(c.get('overrides'), dict):   # Home Circuit: {overrides: [{component: guid}]}
                ovl = [dict(o, component={'guid': o['component']}) if isinstance(o.get('component'), str) else o
                       for o in c['overrides'].get('overrides') or [] if isinstance(o, dict)]
            for o in ovl or []:
                cg = (o.get('component') or {}).get('guid')
                if cg and o.get('field_name'): sub.setdefault(cg, {})[o['field_name']] = ov_value(o.get('value_storage'))
            for cg, f in ovs.items():          # overrides from further out win
                sub.setdefault(cg, {}).update(f)
            node.children += build_level(lp, sub, stack + [lp], stats, hidden)
    for ch in e.get('children') or []:
        n = build_entity(ch, ovs, stack, stats, hidden)
        if n: node.children.append(n)
    if not node.children and not node.model: return None
    return node

def build_level(path, ovs, stack, stats, hidden):
    j = level_json(path)
    if not j: stats['missing_levels'].add(path); return []
    out = []
    # entities usually sit in segment 0; a few levels (mp_map_sector_x, ...) put an embedded script type there first
    for o in [o for sg in j.get('segments') or [{}] for o in sg.get('exported_objects', [])]:
        for e in o.get('entities') or []:
            n = build_entity(e, ovs, stack, stats, hidden)
            if n: out.append(n)
    return out


# ---- glTF assembly --------------------------------------------------------------------------------------------------
TEX_KEYS = ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'occlusionTexture', 'emissiveTexture')

class Out:
    def __init__(self, out_path):
        self.dir = os.path.dirname(os.path.abspath(out_path))
        self.g = {'asset': {'version': '2.0', 'generator': 'level_export.py'}, 'scene': 0, 'scenes': [{'nodes': []}],
                  'nodes': [], 'meshes': [], 'materials': [], 'textures': [], 'images': [], 'samplers': [],
                  'accessors': [], 'bufferViews': [], 'skins': []}
        self.bin = bytearray()
        self.img = {}; self.smp = {}; self.tex = {}; self.src = {}; self.mesh_var = {}; self.mat_built = {}

    # images / textures, deduplicated by absolute file path
    def image(self, abspath):
        if abspath not in self.img:
            self.g['images'].append({'uri': quote(os.path.relpath(abspath, self.dir).replace(os.sep, '/'))})
            self.img[abspath] = len(self.g['images']) - 1
        return self.img[abspath]

    def texture(self, abspath, sampler=None):
        key = (abspath, json.dumps(sampler, sort_keys=True))
        if key not in self.tex:
            t = {'source': self.image(abspath)}
            if sampler is not None:
                sk = json.dumps(sampler, sort_keys=True)
                if sk not in self.smp: self.g['samplers'].append(sampler); self.smp[sk] = len(self.g['samplers']) - 1
                t['sampler'] = self.smp[sk]
            self.g['textures'].append(t); self.tex[key] = len(self.g['textures']) - 1
        return self.tex[key]

    def source(self, glb):
        """Copy a model glb's buffers, accessors, materials and meshes once; returns its index maps."""
        if glb in self.src: return self.src[glb]
        g, b = read_glb(glb)
        sdir = os.path.dirname(os.path.abspath(glb))
        while len(self.bin) % 16: self.bin += b'\0'
        base = len(self.bin); self.bin += b
        bv0 = len(self.g['bufferViews'])
        for v in g.get('bufferViews', []):
            v = dict(v); v['buffer'] = 0; v['byteOffset'] = v.get('byteOffset', 0) + base; self.g['bufferViews'].append(v)
        acc0 = len(self.g['accessors'])
        for a in g.get('accessors', []):
            a = json.loads(json.dumps(a))
            if 'bufferView' in a: a['bufferView'] += bv0
            sp = a.get('sparse')
            if sp:
                sp['indices']['bufferView'] += bv0; sp['values']['bufferView'] += bv0
            self.g['accessors'].append(a)
        texmap = []
        for t in g.get('textures', []):
            im = g['images'][t['source']]
            if 'uri' not in im: texmap.append(None); continue
            p = os.path.normpath(os.path.join(sdir, unquote(im['uri'])))
            texmap.append(self.texture(p, g['samplers'][t['sampler']] if 'sampler' in t else None))
        mat0 = len(self.g['materials'])
        for m in g.get('materials', []):
            m = json.loads(json.dumps(m)); self._remap_tex(m, texmap); self.g['materials'].append(m)
        def remap_mesh(me):
            me = json.loads(json.dumps(me))
            for p in me['primitives']:
                p['attributes'] = {k: v + acc0 for k, v in p['attributes'].items()}
                if 'indices' in p: p['indices'] += acc0
                if 'material' in p: p['material'] += mat0
                if 'targets' in p: p['targets'] = [{k: v + acc0 for k, v in t.items()} for t in p['targets']]
            return me
        meshes = [remap_mesh(me) for me in g.get('meshes', [])]
        root = g['scenes'][0]['nodes'][0]
        info = {'g': g, 'meshes': meshes, 'mat0': mat0, 'acc0': acc0, 'root': root, 'mesh_idx': {}}
        self.src[glb] = info
        return info

    def _remap_tex(self, m, texmap):
        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k in TEX_KEYS and isinstance(v, dict) and 'index' in v and v['index'] is not None:
                        v['index'] = texmap[v['index']]
                    walk(v)
        walk(m)
        for k in TEX_KEYS:   # drop references to textures that weren't copied
            for d in (m, m.get('pbrMetallicRoughness', {})):
                if k in d and d[k].get('index') is None: del d[k]

    def material_variant(self, mat_index, ov):
        """A copy of output material mat_index with a placement's material_uniform_override values (ov {name: value})
        applied: Emissive_Scale / Emissive_Color recompute the emissive factor (main shaders: Emissive_Color x
        Emissive_Scale); every override is kept in extras.uniform_overrides."""
        key = (mat_index, json.dumps(ov, sort_keys=True))
        if not hasattr(self, '_variants'): self._variants = {}
        if key in self._variants: return self._variants[key]
        m = json.loads(json.dumps(self.g['materials'][mat_index])); ex = m.setdefault('extras', {})
        u = dict(ex.get('uniforms') or {}); old_s = u.get('Emissive_Scale'); u.update(ov)
        if 'Emissive_Scale' in ov or 'Emissive_Color' in ov:
            ef = m.get('emissiveFactor')
            ns = float(u['Emissive_Scale']) if isinstance(u.get('Emissive_Scale'), (int, float)) else 1.0
            if 'Emissive_Color' in ov or not ef or not isinstance(old_s, (int, float)) or abs(old_s) < 1e-9:
                ec = u.get('Emissive_Color') if isinstance(u.get('Emissive_Color'), dict) else {}
                ef = [float(ec.get(c, 1.0 if ef else 0.0)) * ns for c in 'xyz']
            else: ef = [float(x) * ns / float(old_s) for x in ef]
            if any(abs(x) > 1e-9 for x in ef) and 'emissiveTexture' in m: m['emissiveFactor'] = ef
            else: m.pop('emissiveFactor', None); m.pop('emissiveTexture', None)
        ex['uniforms'] = u; ex['uniform_overrides'] = ov
        self.g['materials'].append(m); self._variants[key] = len(self.g['materials']) - 1
        return self._variants[key]

    def material_for(self, mguid):
        """glTF material built from a material GUID (plain PBR path of model_export)."""
        if mguid in self.mat_built: return self.mat_built[mguid]
        import model_export as ME
        ex = ME.material_info(EXT[0], mguid)
        mat = {'name': os.path.basename(ex.get('material') or mguid).split('.')[0],
               'pbrMetallicRoughness': {'baseColorFactor': [0.8, 0.8, 0.8, 1], 'metallicFactor': 0, 'roughnessFactor': 0.7}}
        if ex.get('cull_mode') == 'k_vgpu_cull_mode_none': mat['doubleSided'] = True
        rt = ex.get('render_type', '')
        if 'blend' in rt or 'transparent' in rt: mat['alphaMode'] = 'BLEND'
        elif any(k in rt for k in ('mask', 'cutout', 'alpha_test', 'clip')): mat['alphaMode'] = 'MASK'
        tex = {k.lower().lstrip('_'): v for k, v in (ex.get('textures') or {}).items()}
        def pick(role): return ME.pick_tex(tex, role)
        smp = {'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}
        p = pick('base'); base_png = p
        if p:
            mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': self.texture(os.path.abspath(p), smp)}
            mat['pbrMetallicRoughness']['baseColorFactor'] = [1, 1, 1, 1]
        p = pick('normal')
        if p: mat['normalTexture'] = {'index': self.texture(os.path.abspath(p), smp)}
        p = pick('rmao')
        if p:
            try:
                orm = os.path.abspath(ME.orm_png(p))
                i = self.texture(orm, smp)
                mat['pbrMetallicRoughness']['metallicRoughnessTexture'] = {'index': i}
                mat['pbrMetallicRoughness']['metallicFactor'] = 1; mat['pbrMetallicRoughness']['roughnessFactor'] = 1
                mat['occlusionTexture'] = {'index': i}
            except Exception: pass
        p = pick('emissive')
        if p:
            mat['emissiveTexture'] = {'index': self.texture(os.path.abspath(p), smp)}; mat['emissiveFactor'] = [1, 1, 1]
        sp = ME.special_material(ex, tex, has_base='baseColorTexture' in mat['pbrMetallicRoughness'])
        if sp:   # water / compiled-in terrain albedo (see model_export.special_material)
            pbr = mat['pbrMetallicRoughness']
            if sp.get('no_base'): pbr.pop('baseColorTexture', None)
            if sp.get('no_orm'):
                pbr.pop('metallicRoughnessTexture', None); mat.pop('occlusionTexture', None)
            if sp.get('base'):
                pbr['baseColorTexture'] = {'index': self.texture(os.path.abspath(sp['base']), smp)}; pbr['baseColorFactor'] = [1, 1, 1, 1]
            if sp.get('normal'): mat['normalTexture'] = {'index': self.texture(os.path.abspath(sp['normal']), smp)}
            if sp.get('factors'): pbr.update(sp['factors'])
            if sp.get('base_factor'): pbr['baseColorFactor'] = sp['base_factor']
            if sp.get('base_clamp') and base_png and not sp.get('base'):          # clamp-to-edge sampler
                pbr['baseColorTexture'] = {'index': self.texture(os.path.abspath(base_png), dict(smp, wrapS=33071, wrapT=33071))}
            if sp.get('base_xf') and 'baseColorTexture' in pbr:      # KHR_texture_transform on the colour map
                pbr['baseColorTexture'] = dict(pbr['baseColorTexture'], extensions={'KHR_texture_transform': sp['base_xf']})
                if 'KHR_texture_transform' not in self.g.setdefault('extensionsUsed', []): self.g['extensionsUsed'].append('KHR_texture_transform')
            ex = dict(ex, **sp.get('note', {}))
        pbr = mat['pbrMetallicRoughness']
        if mat.get('alphaMode') == 'BLEND' and 'baseColorTexture' not in pbr:   # glass: its colour and opacity
            pbr['baseColorFactor'] = ME.glass_factor(ex.get('uniforms'), pbr['baseColorFactor'])
        mat['extras'] = ex
        self.g['materials'].append(mat)
        self.mat_built[mguid] = len(self.g['materials']) - 1
        return self.mat_built[mguid]

    def mesh(self, info, mi, mats, uov=None):
        """Output mesh index for source mesh mi with the instance's material GUIDs and uniform overrides
        (uov {slot: {uniform: value}}) applied."""
        me = info['meshes'][mi]; uov = uov or {}
        swap = {}; ovs = {}
        for p in me['primitives']:
            if 'material' not in p: continue
            m = self.g['materials'][p['material']]
            ex = m.get('extras') or {}
            if 'card_of' in ex or 'shell_of' in ex: continue           # fur variants keep their material
            want = mats.get(m.get('name'))
            if want and want != ex.get('material_guid'): swap[p['material']] = want
            ov = dict(uov.get('') or {}, **(uov.get(m.get('name')) or {}))       # slot '' = every slot
            if ov: ovs[p['material']] = json.dumps(ov, sort_keys=True)
        key = (mi, tuple(sorted(swap.items())), tuple(sorted(ovs.items())))
        if key not in info['mesh_idx']:
            me2 = json.loads(json.dumps(me))
            for p in me2['primitives']:
                src = p.get('material')
                if src in swap: p['material'] = self.material_for(swap[src])
                if src in ovs: p['material'] = self.material_variant(p['material'], json.loads(ovs[src]))
            # shadow-only materials (shadow_caster proxies) are never drawn visibly in-game: leave them out
            me2['primitives'] = [p for p in me2['primitives'] if not self.shadow_only(p.get('material'))]
            if me2['primitives']:
                self.g['meshes'].append(me2)
                info['mesh_idx'][key] = len(self.g['meshes']) - 1
            else: info['mesh_idx'][key] = None
        return info['mesh_idx'][key]

    def shadow_only(self, mat_index):
        if mat_index is None: return False
        ex = self.g['materials'][mat_index].get('extras') or {}
        sc = ex.get('shadow_casting')
        if sc is None and ex.get('material_guid'):
            if not hasattr(self, '_sc'): self._sc = {}
            g = ex['material_guid']
            if g not in self._sc:
                import model_export as ME
                try: self._sc[g] = ME.material_info(EXT[0], g).get('shadow_casting')
                except Exception: self._sc[g] = None
            sc = self._sc[g]
        return sc == 'k_vrender_shadow_casting_only'

    def instance(self, glb, mats, uov=None):
        """Copy the model's node tree (below its Y-up root) and skins; returns the new child node indices."""
        info = self.source(glb); g = info['g']
        nodes = g['nodes']; nmap = {}
        def copy(i):
            n = nodes[i]; m = {k: v for k, v in n.items() if k not in ('children', 'mesh', 'skin')}
            self.g['nodes'].append(m); j = len(self.g['nodes']) - 1; nmap[i] = j
            if 'mesh' in n:
                mi = self.mesh(info, n['mesh'], mats, uov)
                if mi is not None: m['mesh'] = mi
            kids = [copy(c) for c in n.get('children', [])]
            if kids: m['children'] = kids
            return j
        tops = [copy(c) for c in nodes[info['root']].get('children', [])]
        skin_map = {}
        for i, n in enumerate(nodes):
            if 'skin' in n and i in nmap and 'mesh' in self.g['nodes'][nmap[i]]:   # (mesh may be dropped: shadow-only)
                s = n['skin']
                if s not in skin_map:
                    sk = dict(g['skins'][s]); sk['joints'] = [nmap[j] for j in sk['joints']]
                    if 'skeleton' in sk: sk['skeleton'] = nmap.get(sk['skeleton'], sk['skeleton'])
                    if 'inverseBindMatrices' in sk: sk['inverseBindMatrices'] += info['acc0']
                    self.g['skins'].append(sk); skin_map[s] = len(self.g['skins']) - 1
                self.g['nodes'][nmap[i]]['skin'] = skin_map[s]
        return tops

    def emit(self, n):
        node = {'name': n.name}
        M = n.M
        if not np.allclose(M, np.eye(4), atol=1e-7): node['matrix'] = [float(x) for x in M.T.reshape(-1)]
        self.g['nodes'].append(node); idx = len(self.g['nodes']) - 1
        kids = []
        if n.model:
            kids += self.instance(n.model, n.meta['materials'], n.meta.get('uniform_overrides'))
            node['extras'] = {'model_asset': n.meta['model_asset']}
        if getattr(n, 'guid', None): node.setdefault('extras', {})['entity_guid'] = n.guid
        kids += [self.emit(c) for c in n.children]
        if kids: self.g['nodes'][idx]['children'] = kids
        return idx

    def finish(self, roots, name, extras):
        root = {'name': name, 'rotation': [-0.70710678, 0, 0, 0.70710678]}
        self.g['nodes'].append(root); ri = len(self.g['nodes']) - 1
        kids = [self.emit(r) for r in roots]
        if kids: self.g['nodes'][ri]['children'] = kids
        self.g['scenes'][0]['nodes'] = [ri]
        self.g['scenes'][0]['extras'] = extras
        for k in ('skins', 'samplers', 'textures', 'images', 'materials', 'meshes', 'accessors', 'bufferViews'):
            if not self.g[k]: del self.g[k]


# ---- driver ---------------------------------------------------------------------------------------------------------
def init(ext, models, tex):
    EXT[0] = ext; MODELS[0] = models; TEX[0] = tex
    gp = os.path.join(ext, '..', 'work', 'guid_index.json')      # the game's own index, beside its extracted/ folder
    if not os.path.exists(gp): gp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'guid_index.json')
    G.update(json.load(open(gp)))
    import model_export as ME
    ME.EXTRACTED[0] = ext; ME.TEXDIR[0] = tex; ME.GUIDS.update(G)

def export(path, out, hidden):
    stats = {'placed': 0, 'hidden': 0, 'missing': 0, 'cycles': 0, 'missing_paths': set(), 'missing_levels': set()}
    roots = build_level(path, {}, [path], stats, hidden)
    if not stats['placed']: return path, out, stats, 'no models'
    O = Out(out)
    O.finish(roots, os.path.basename(path), {'level': path})
    used_ext = set()
    for m in O.g.get('materials', []):
        for k in (m.get('extensions') or {}): used_ext.add(k)
    if used_ext: O.g['extensionsUsed'] = sorted(used_ext)
    write_glb(out, O.g, O.bin)
    stats['unique_models'] = len(O.src); stats['bytes'] = os.path.getsize(out)
    return path, out, stats, ''

def job(a):
    path, out, hidden, force = a
    if os.path.exists(out) and not force: return path, out, None, 'exists'
    try:
        return export(path, out, hidden)
    except Exception as e:
        import traceback
        return path, out, None, 'fail: %s %s' % (type(e).__name__, traceback.format_exc()[-600:])

def default_levels(ext):
    out = []
    for dp, dn, fn in os.walk(os.path.join(ext, 'data')):
        for f in fn:
            if f.endswith('.level.package') and not f.startswith('._'):
                lv = os.path.join(dp, f[:-len('.package')])
                if os.path.exists(lv) and not any(w in f for w in SKIP_WORDS):
                    out.append('/' + os.path.relpath(lv, ext))
    return sorted(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('extracted'); ap.add_argument('models_out'); ap.add_argument('textures_out'); ap.add_argument('out')
    ap.add_argument('levels', nargs='*', help='level paths (/data/....level); default: every loadable level')
    ap.add_argument('--filter', help='export every .level whose path contains this')
    ap.add_argument('--hidden', action='store_true', help='also place models whose component is visible = false')
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    ext = os.path.abspath(a.extracted)
    import typedb
    typedb.use_for(ext)
    if a.levels: levels = ['/' + p.lstrip('/') for p in a.levels]
    elif a.filter:
        levels = sorted('/' + os.path.relpath(os.path.join(dp, f), ext) for dp, dn, fn in os.walk(os.path.join(ext, 'data'))
                        for f in fn if f.endswith('.level') and not f.startswith('._')
                        and a.filter in os.path.join(dp, f))
    else: levels = default_levels(ext)
    print('levels', len(levels), flush=True)
    jobs = [(p, os.path.join(a.out, p.lstrip('/') + '.glb'), a.hidden, a.force) for p in levels]
    rows = []; stats = {}
    with ProcessPoolExecutor(a.j, initializer=init, initargs=(ext, os.path.abspath(a.models_out),
                                                                 os.path.abspath(a.textures_out))) as ex:
        for i, (path, out, st, note) in enumerate(ex.map(job, jobs, chunksize=1), 1):
            k = 'ok' if st and not note else (note.split(':')[0] or 'ok')
            stats[k] = stats.get(k, 0) + 1
            if note.startswith('fail'): print(path, note)
            if st:
                rows.append([path, st['placed'], st.get('unique_models', 0), st['hidden'], st['missing'],
                             round(st.get('bytes', 0) / 1e6, 1), note,
                             '; '.join(sorted(st['missing_paths'])[:20])])
            if i % 25 == 0 or len(jobs) < 25: print(i, len(jobs), stats, flush=True)
    print('done', stats)
    if not a.levels and not a.filter:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, '_index.csv'), 'w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['level', 'placed', 'unique_models', 'hidden', 'missing', 'mb', 'note', 'missing_models'])
            w.writerows(rows)

if __name__ == '__main__':
    main()
