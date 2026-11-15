#!/usr/bin/env python3
"""Default uniform values and default texture bindings of a compiled shader graph (*.shader_graph.import).

A _vrender_shader_graph_t's `default_uniform_buffer_data` and `texture_bindings` point at objects whose struct types
are generated per shader graph and described only in the file's own 'typeinfo' segment (not in types.c.import), so
vbin.py decodes them as their empty base types. This reads that local type info directly:
  field record: ... u64 type ref (0xbfff<<48 | rtti index) | u32 name_len | name (inline, NUL padded) ...
                bit offset of the field at name + 0x44
  uniform buffer: GPU-visible data starts after the 16-byte {vtable, padding} header (so shader c[0x5][x] = byte 16+x)
  texture binding (_vrender_texture_binding_t, 72 bytes): texture handle u64 = 0xcfff<<48 | rtti index of the texture

usage: python -I tools/sg_defaults.py file.shader_graph.import [...]   (prints JSON)
"""
import json, os, re, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vbin

M48 = (1 << 48) - 1
SG_OBJ_UB, SG_OBJ_TB = 48, 80          # field offsets in _vrender_shader_graph_t
SIZES = {'vec2f_t': 8, 'vec3f_t': 12, 'vec4f_t': 16, 'vbool32_t': 4, 'f32': 4, 'u32': 4, 's32': 4}


def _fields(img):
    d = img.d; segs = {n: b for n, b in img.segs}
    if 'typeinfo' not in segs: return []
    ti = segs['typeinfo']
    nxt = min([b for n, b in img.segs if b > ti] + [len(d)])
    out = []
    for m in re.finditer(rb'[A-Za-z_][A-Za-z0-9_]{1,60}\0', d[ti:nxt]):
        a = ti + m.start(); name = m.group()[:-1].decode()
        if a < ti + 12 or struct.unpack_from('<I', d, a - 4)[0] != len(name): continue
        tref = struct.unpack_from('<Q', d, a - 12)[0]
        tname = img.rtti_name(tref & 0xffffffff) if tref >> 48 == 0xbfff else None
        bits = struct.unpack_from('<I', d, a + 0x44)[0] if a + 0x48 <= len(d) else None
        out.append((name, tname, bits))
    return out


def _deref(img, base, off):
    v = struct.unpack_from('<Q', img.d, base + off)[0]
    if v == 0: return None
    tag, low = v >> 48, v & M48
    segs = [b for n, b in img.segs if n != 'vbin-2']
    if tag == 0x8fff: return base + low
    if 0x9000 <= tag < 0x9010 and tag - 0x9000 < len(segs): return segs[tag - 0x9000] + low
    return None


def read(path, guid_names=None):
    img = vbin.Image(open(path, 'rb').read()); d = img.d
    segs = [b for n, b in img.segs if n != 'vbin-2']
    obj = None
    # the shader graph is the first exported object of the 'default' segment: locate via vbin's decoder offsets
    for seg, b, o, t in vbin.Decoder(img, 0).roots():
        if t is not None and vbin.T.tname(vbin.T.get(t) if not isinstance(t, dict) else t) == '_vrender_shader_graph_t':
            obj = b + o; break
    if obj is None: return None
    ub, tb = _deref(img, obj, SG_OBJ_UB), _deref(img, obj, SG_OBJ_TB)
    # group fields into structs: each local struct starts with a 'vtable' field
    groups, cur = [], None
    for name, tname, bits in _fields(img):
        if name == 'vtable': cur = []; groups.append(cur); continue
        if cur is not None and bits is not None and bits % 8 == 0 and not name.startswith('edit_') and name not in ('bitmask', 'std140', 'veclipse'):
            cur.append((name, tname, bits // 8))
    uniforms, textures = {}, {}
    for g in groups:
        if any(t == 'vrender_texture_binding_t' for _, t, _ in g):
            if tb is None: continue
            for name, t, off in g:
                if t != 'vrender_texture_binding_t': continue
                h = struct.unpack_from('<Q', d, tb + off)[0]
                if h >> 48 == 0xcfff:
                    ref = img.rtti_name(h & 0xffffffff)
                    if ref.startswith('import:'):
                        g_ = ref[7:]; textures[name] = (guid_names or {}).get(g_, g_)
        elif ub is not None:
            g = sorted(g, key=lambda x: x[2])
            for i, (name, t, off) in enumerate(g):
                if name == 'padding': continue
                size = SIZES.get(t) or 4   # unresolved local typedefs here are scalar floats
                raw = d[ub + off:ub + off + size]
                if t == 'vbool32_t' or name.startswith('_receive'):
                    uniforms[name] = bool(struct.unpack_from('<I', raw)[0]); continue
                if name == '_decal_mask': continue
                n = size // 4
                vals = list(struct.unpack_from('<%df' % n, raw)) if n else []
                if t in ('vec2f_t', 'vec3f_t', 'vec4f_t'):
                    uniforms[name] = dict(zip('xyzw', vals))
                elif n == 1:
                    uniforms[name] = vals[0]
    return {'uniforms': uniforms, 'textures': textures}


if __name__ == '__main__':
    gi = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'guid_index.json')
    names = json.load(open(gi)) if os.path.exists(gi) else {}
    print(json.dumps({p: read(p, names) for p in sys.argv[1:]}, indent=1))
