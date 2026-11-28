"""veclipse reflection database (data/game/types.c.import) keyed by fnv1a64 type hash.

The database is the game's own: Star Fox (2026) by default (extracted/ next to tools/). Set VECLIPSE_TYPES to
another game's types.c.import (e.g. MKLHC/extracted/data/game/types.c.import for Mario Kart Live: Home Circuit)
before the first lookup; the cache goes to the work/ folder beside that extracted/ folder. Exporters set it from
their `extracted` argument (see use_for()).
"""
import json, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'extracted', 'data', 'game', 'types.c.import')
CACHE = os.path.join(HERE, '..', 'work', 'typedb.pkl')

def g2h(g):
    """Type GUID string -> fnv1a64 type hash. Star Fox prints type GUIDs as 00000001-0000-0000-xxxx-xxxxxxxxxxxx
    (bytes shuffled); Home Circuit's older engine as 00000001-00000000-<low u32>-<high u32>."""
    parts = g.split('-')
    if len(parts) == 4:
        return (int(parts[3], 16) << 32) | int(parts[2], 16)
    s = g.replace('-', '')[16:]
    return (int(s[8:16], 16) << 32) | (int(s[4:8], 16) << 16) | int(s[2:4] + s[0:2], 16)

def use_for(extracted):
    """Select the database of the game extracted to EXTRACTED (sets VECLIPSE_TYPES, inherited by worker processes)
    when that folder has its own types.c.import that isn't the default one. Call before the first lookup."""
    p = os.path.abspath(os.path.join(extracted, 'data', 'game', 'types.c.import'))
    if os.path.exists(p) and p != os.path.abspath(SRC):
        os.environ['VECLIPSE_TYPES'] = p

BUILTIN = {  # guid suffix -> (kind, size_bytes)
    'a238-0d3a9fa95da1': ('u8', 1), '8450-0d409fb059a1': ('s8', 1),
    '2119-7a0887213ea9': ('u16', 2), '2bab-843498e110a9': ('s16', 2),
    '8fbf-7a02871ab2a9': ('u32', 4), '75b5-843a98e804a9': ('s32', 4),
    'f459-79f48709baa9': ('u64', 8), '763b-842c98d700a9': ('s64', 8),
    '5b5b-eaf52fd6fb15': ('f32', 4), 'f239-d89c55caba5c': ('f16', 2),
    '0bed-ad15fbead88d': ('bool', 1), '458e-ef95690d0c9e': ('fx24', 4),
    '033a-1772b9841656': ('guid', 16), '0f0f-c51b7c875119': ('vstring', 8),
    'fa15-4a9de52c184b': ('string', 8), '4ff3-89cd82a08182': ('voidptr', 8),
    '6a7f-d84ffbada4dd': ('vtable', 8), '8247-4fad89c1481a': ('voidptr', 8),
    '313f-ca4860a8e4f2': ('void', 0), 'c5ee-98b552cc2d6e': ('buffer', 24),
}

def load():
    src, cache = SRC, CACHE
    if os.environ.get('VECLIPSE_TYPES'):
        src = os.path.abspath(os.environ['VECLIPSE_TYPES'])
        cache = os.path.join(os.path.dirname(src), '..', '..', '..', 'work', 'typedb.pkl')
        os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(src):
        return pickle.load(open(cache, 'rb'))
    objs = json.load(open(src))['segments'][0]['exported_objects']
    db = {}
    for o in objs:
        db[g2h(o['$guid'])] = o
    for g, (k, sz) in BUILTIN.items():
        db[g2h('00000000-0000-0000-' + g)] = {'kind': 'builtin', 'name': k, 'size': sz}
    byguid = {o['$guid']: g2h(o['$guid']) for o in objs}
    for g in BUILTIN: byguid['00000000-0000-0000-' + g] = g2h('00000000-0000-0000-' + g)
    pickle.dump((db, byguid), open(cache, 'wb'))
    return db, byguid

_LOADED = []
def _db():
    if not _LOADED: _LOADED.append(load())
    return _LOADED[0][0]
def __getattr__(name):   # typedb.DB / typedb.BYGUID, loaded on first use
    if name in ('DB', 'BYGUID'):
        _db(); return _LOADED[0][0 if name == 'DB' else 1]
    raise AttributeError(name)
def get(guid_or_hash):
    h = guid_or_hash if isinstance(guid_or_hash, int) else g2h(guid_or_hash)
    return _db().get(h)
def tname(t):
    if t is None: return '?'
    return t.get('name') or t.get('$name') or '?'
def by_name(n):
    for h, o in _db().items():
        if o.get('name') == n: return o
def show(n):
    o = by_name(n) if isinstance(n, str) else n
    print(tname(o), o.get('kind'), o.get('size_bits'))
    offs = {x['name_hash']: x for x in o.get('field_offsets', [])}
    for f in o.get('fields', []):
        t = get(f['type'])
        fo = offs.get(f['name_hash'], {})
        ob = f.get('offset_bits', fo.get('offset_bits'))
        print('  %6s %-34s %-40s %s' % (ob // 8 if ob is not None else '?', f['name'], tname(t), (t or {}).get('kind', '')))
