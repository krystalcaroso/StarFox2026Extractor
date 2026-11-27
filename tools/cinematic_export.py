#!/usr/bin/env python3
"""Export the game's cinematics (*.cinematic) as animated glTF scenes, one .glb per cinematic scene, plus a sidecar
.json with shots, subtitles and audio cues.

A .cinematic (JSON) holds scenes; each scene names a stage level (`stage.level`, the set and every bound entity) and
a tree of tracks. Each track is bound to an entity of the stage by GUID (`entity_ref`), or to an entity inside a
cinematic stub prefab (`stub_id` + the entity's GUID inside the stub's level). Clips used here:
  _vcinematic_clip_timeline_t   `timeline.imported_data` -> *.timeline.fbx.import (_vtimeline_imported_data_t):
                                keyframed fields of the entity: transform position (per axis) / rotation (quaternion)
                                / scale, camera vertical_fov (degrees). The values replace the entity's local transform.
  _vcinematic_clip_animation_t  `animation` -> .animation -> `src` .anim.fbx.import (Granny): the skeleton of the
                                entity's model, relative to the entity (not recentred, unlike anims_out).
  _vcinematic_clip_subtitle_t / _sfx_event_t / _make_visible_t / _framerate_t / _script_event_t: sidecar only.
Clip timing (checked against shot cuts): active on the scene timeline over [start, start + duration - crop], source
time = t - start + crop. After a clip ends its last value holds until another clip drives the same field; before the
first clip the entity keeps its stage transform. When clips overlap, the one that started last wins.
Key interpolation: linear (quaternions: normalised lerp), cubic Bezier (Hermite with the key's tangents in units per
second; 121 weighted keys are treated as unweighted), constant.

Output per scene: <out>/<cinematic path>/<cinematic>__<scene>.glb with
  - the stage level's models placed as in level_export.py (including models that start hidden), node TRS instead of
    matrices so they can be animated;
  - one animation, "<cinematic>__<scene>", covering the whole scene, sampled at --fps plus a key just before every clip
    boundary so camera cuts are hard cuts;
  - a glTF camera on each camera entity (looking along the entity's -X with +Z up, like the engine), yfov animated
    through KHR_animation_pointer when a timeline drives vertical_fov;
and <same name>.json: scene length, the multiplayer map (map_glb, a path inside levels_out/), shots (camera clips), subtitles (line id, speaker, text in every language, the
voice-line files in audio_out), sound events (Wwise event -> FLACs in audio_out via audio_plan.csv; voice lines
triggered as sound events carry `voice` = {language: file} instead), make-visible
ranges, frame-rate changes and script events.

Visibility: an entity is hidden (scale 0, the usual glTF stand-in for visibility) while a timeline sets its model's
`visible` to false; an entity with make-visible clips, or one that starts disabled in the stage and is driven by the
cinematic, is shown only while one of those clips is active. Other disabled entities are left out.
Timeline clips store their tracks either in a *.timeline.fbx.import (camera and object paths baked from Maya) or
inline in the .cinematic (hand-keyed; default fields omitted: time 0, value 0 / false, timing 'undefined' = linear).
Lights: the stage's spot / point / area / sun lights as KHR_lights_punctual (game units converted, animated light
fields through KHR_animation_pointer). Post-processing and probes are exported as data, not applied: scene extras
`post` (the stage's fog / bloom / AO / grading / ... components), `post_keys` (per-shot overrides) and `probes`.
Branches on game state follow --set (default: the best outcome); the sidecar also carries music, gain_db,
screen_fade, destroy (entities removed by environment scripts) and the mission map for mission cinematics.
Not exported: particle effects (vfx timelines) and UI.

usage: python -I tools/cinematic_export.py extracted models_out textures_out cinematics_out [cinematic ...]
                                          [--filter S] [--fps 30] [--set VAR=VALUE ...] [-j N] [--force]
"""
import argparse, re, csv, glob, json, math, os, sys, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import level_export as LE
from anim_export import add_accessor, write_glb, continuous_quats, scale_from_ss

CLIP = {'timeline': '_vcinematic_clip_timeline_t', 'animation': '_vcinematic_clip_animation_t',
        'subtitle': '_vcinematic_clip_subtitle_t', 'sfx': '_vcinematic_clip_sfx_event_t',
        'visible': '_vcinematic_clip_make_visible_t', 'framerate': '_vcinematic_clip_framerate_t',
        'script': '_vcinematic_clip_script_event_t', 'credits': '_vcinematic_clip_credits_page_t',
        'unskippable': '_vcinematic_clip_unskippable_t', 'vfx': '_vcinematic_clip_vfx_timeline_t'}
KIND_OF = {v: k for k, v in CLIP.items()}       # clip type name -> kind
# Lights (spot_light / point_light / area_light / sun_light). Fields at their default are omitted (defaults from the
# vscripts); a vector field that is present but omits a component has that component's default there (proven
# 2026-11-17 from prefab bases vs their overrides: colour {y:.429,z:.429} = the sun's (1,.429,.429); was read as 0). The game's light loop (main.frag and
# every shader graph, disassembled): a local light shines along its entity's -X; distance falloff
# saturate(1 - (d^2/r^2)^2)^2 / (d^2 + 1) with d and r in metres (scene units are cm); spot cone
# saturate(cos * scale + bias)^2; contribution colour * power * NdotL / pi (spot) or / (4 pi) (point, area), so that
# factor is the light's intensity in candela. Cone angles are full angles (data goes up to 250 degrees). A sun's
# light travels along its entity rotation applied to its `direction`; intensity is illuminance (pi = white at 1.0).
LIGHT_DEF = {
    'spot_light': {'enabled': True, 'temperature': 0.0, 'power': 40.0, 'bounding_radius': 800.0, 'outer_angle': 90.0,
                   'inner_angle': 60.0, 'cast_shadows': False, 'shadow_outer_angle': 0.0, 'shadow_inner_angle': 0.0, 'volumetric_fog_strength': 1.0, 'color': [1.0, 1.0, 1.0]},
    'area_light': {'enabled': True, 'temperature': 0.0, 'power': 40.0, 'bounding_radius': 800.0, 'outer_angle': 90.0,
                   'inner_angle': 60.0, 'width': 10.0, 'height': 10.0, 'cast_shadows': False, 'shadow_outer_angle': 0.0, 'shadow_inner_angle': 0.0, 'volumetric_fog_strength': 1.0, 'color': [1.0, 1.0, 1.0]},
    'point_light': {'enabled': True, 'temperature': 0.0, 'power': 40.0, 'bounding_radius': 800.0, 'cast_shadows': False,
                    'volumetric_fog_strength': 1.0, 'color': [1.0, 1.0, 1.0]},
    'sun_light': {'enabled': True, 'temperature': 0.0, 'intensity': math.pi, 'color': [1.0, 1.0, 1.0],
                  'direction': [1.0, 0.0, 0.0]}}
LIGHT_ANIM = ('enabled', 'power', 'intensity', 'temperature', 'bounding_radius', 'outer_angle', 'inner_angle',
              'color.x', 'color.y', 'color.z')
LIGHT_UNIT = 1e4        # glTF intensity = candela x 1e4: distances are centimetres, the falloff works in metres
# The stage's camera/post-process settings (fields as the level sets them; omitted fields are at the vscript's
# default): written to the scene extras as 'post' {component: fields}, the highest-priority enabled one of each.
POST_COMPS = ('fog', 'bloom', 'ambient_occlusion', 'color_grading', 'presentation_adjustments', 'shadow_settings',
              'depth_of_field', 'camera_global_settings')

def kelvin_rgb(T):
    """Linear RGB of a black body at T kelvin (Helland's fit of the Planckian locus), luminance 1."""
    t = max(float(T), 1000.0) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(x, 0.0), 255.0) / 255.0 for x in (r, g, b)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return [x / y for x in c]

def light_values(kind, f):
    """Game light fields -> glTF KHR_lights_punctual values (intensity, colour, range, cone half-angles in radians)."""
    on = 1.0 if f.get('enabled', True) else 0.0
    col = list(f['color'])
    if f.get('temperature', 0.0) > 0: col = [a * b for a, b in zip(col, kelvin_rgb(f['temperature']))]
    if kind == 'sun_light': return {'intensity': on * f['intensity'], 'color': col}
    # main.frag's light loop: factor = (type == spot) ? 1/pi : 1/(4 pi); area_rect (type 3) lights take the 1/(4 pi)
    # branch but keep their cone (the packer writes cone scale/bias for them, apex pushed back by half the diagonal)
    inten = on * f['power'] / (math.pi if kind == 'spot_light' else 4 * math.pi) * LIGHT_UNIT
    v = {'intensity': inten, 'color': col, 'range': f['bounding_radius']}
    if kind != 'point_light':
        o = min(math.radians(max(f['outer_angle'], 0.1)) / 2, math.pi / 2)
        v['outer'] = o; v['inner'] = min(math.radians(max(f['inner_angle'], 0.0)) / 2, o * 0.999)
    return v

def _quat_from_to(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    c = np.cross(a, b); d = float(np.dot(a, b))
    if d < -0.999999:
        ax = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]); ax /= np.linalg.norm(ax)
        return [float(ax[0]), float(ax[1]), float(ax[2]), 0.0]
    q = np.array([c[0], c[1], c[2], 1.0 + d]); q /= np.linalg.norm(q); return [float(x) for x in q]

CUT_EPS = 1e-3                                  # seconds: key just before a clip boundary
# glTF camera looks along -Z with +Y up; engine cameras look along -X with +Z up (measured: the shot's subject is on
# the camera entity's -X axis in every shot of corneria_intro)
CAM_FIX = [0.5, 0.5, 0.5, 0.5]                # quaternion xyzw mapping glTF camera axes into the entity's space
STUB_PREFAB = 'cinematic_stub_prefab.vscript.import'
# Multiplayer cinematics (environments/multiplayer/mp_<map>_*.cinematic) are cameras over the map the match is played
# on; their stage holds only the camera. The sidecar names that map's level_export glb (path inside levels_out/).
MP_MAPS = {'corneria': 'mp_map_corneria.level', 'fichina': 'mp_map_fichina.level', 'katina': 'mp_map_katina.level',
           'space': 'mp_map_space.level', 'venom': 'mp_map_venom/mp_map_venom.level',
           'sectorx': 'mp_map_sector_x/mp_map_sector_x.level', 'sector_x': 'mp_map_sector_x/mp_map_sector_x.level'}
LOCS = {}; AUDIO = {}; VO = {}; OUTDIRS = {}; AUDIO_DIR = ['']
GAIN = {}                          # audio_out file -> static mix level in dB (wwise.source_gains)
MUSIC_ENUM = []                    # music_manager.music_id enum: index -> name (prefab overrides store the index)
MUSIC_TIMING = {}                  # music source id -> (play_at, begin_trim, end_trim, duration) s (wwise.music_track_timing)
MUSIC = {}                         # music id (k_music_id_...) -> Wwise event name (global.level music manager)
MUSIC_TRIG = {}                    # entity guid -> music id of its cinematic_music_trigger
SCENE_MUSIC = {}                   # cinematic path -> (music id, how it was found): music the game starts with it
STATE = {}                         # --set overrides of the game-state variables cinematics branch on

# Branches: tracks, clips and scenes can carry a condition on game state (falco_is_alive, great_fox_is_damaged, ...).
# The game plays only what matches the current state; exporting every branch at once would overlap alternate shots and
# lines. Default state = the best outcome: everyone alive, nothing damaged or low on health, objectives met.
TRUE_BY_DEFAULT = ('_is_alive', '_is_present', '_stealth_success', 'hits_achieved')
def state_value(var, like):
    if var in STATE: return STATE[var]
    if isinstance(like, bool): return var.endswith(TRUE_BY_DEFAULT)
    return 0
def cond_ok(c):
    """Evaluate a cinematic condition against STATE / the defaults; an empty condition is true."""
    if not c: return True
    op = (c.get('logic_operator') or '').replace('k_vcinematic_logic_operator_', '')
    if op:
        a, b = c.get('child_condition_a'), c.get('child_condition_b')
        if op == 'not': return not cond_ok(b or a)
        if op == 'or': return (cond_ok(a) if a else False) or (cond_ok(b) if b else False)
        return cond_ok(a) and cond_ok(b)
    if not c.get('variable_name'): return True
    want = (c.get('comparison_value') or {}).get('value')
    have = state_value(c['variable_name'], want)
    cmp = (c.get('comparison_operator') or '').replace('k_vcinematic_comparison_operator_', '')
    try:
        if cmp == 'not_equal': return have != want
        if cmp == 'less': return have < want
        if cmp == 'less_equal': return have <= want
        if cmp == 'greater': return have > want
        if cmp == 'greater_equal': return have >= want
    except TypeError: return False
    return have == want
def cond_text(c):
    if not c: return ''
    op = (c.get('logic_operator') or '').replace('k_vcinematic_logic_operator_', '')
    if op == 'not': return 'not (%s)' % cond_text(c.get('child_condition_b') or c.get('child_condition_a'))
    if op: return '(%s) %s (%s)' % (cond_text(c.get('child_condition_a')), op, cond_text(c.get('child_condition_b')))
    cmp = {'equal': '==', 'not_equal': '!=', 'less': '<', 'less_equal': '<=', 'greater': '>', 'greater_equal': '>='}.get(
        (c.get('comparison_operator') or '').replace('k_vcinematic_comparison_operator_', ''), '==')
    return '%s %s %s' % (c.get('variable_name'), cmp, json.dumps((c.get('comparison_value') or {}).get('value')))
def cond_vars(c, out):
    """variable -> a value it is compared with (for its type), over everything under c"""
    if isinstance(c, dict):
        if c.get('variable_name'): out.setdefault(c['variable_name'], (c.get('comparison_value') or {}).get('value'))
        for v in c.values(): cond_vars(v, out)
    elif isinstance(c, list):
        for v in c: cond_vars(v, out)
    return out


def ns(c, k):
    v = c.get(k + '_ns')
    return (v or 0) / 1e9


# ---- stage traversal ------------------------------------------------------------------------------------------------
class CNode:
    """Like level_export.Node (and compatible with its Out.emit), plus what the cinematic needs."""
    def __init__(self, name, T, R, S):
        self.name = name; self.T, self.R, self.S = T, R, S; self.M = LE.trs(T, R, S)
        self.children = []; self.model = None; self.meta = None; self.coll = []; self.arena = []; self.rail = []
        self.guid = None; self.camera = None; self.hidden = False; self.disabled = False; self.socket = None
        self.auto_vis = False; self.light = None; self.clip_box = False; self.vis_beh = None

def build_stage(level, stats):
    index = {}
    def entity(e, ovs, stack, stub, pdis=False):
        comps = [LE.comp_fields(c, ovs) for c in e.get('components') or [] if isinstance(c, dict)]
        tr = next((c for c in comps if c.get('vtable') == LE.TRANSFORM), {})
        node = CNode(e.get('name') or 'entity', LE.vec(tr.get('position'), 'xyz', 0.0), LE.quat(tr.get('rotation')),
                     LE.vec(tr.get('scale'), 'xyz', 1.0))
        node.guid = e.get('guid'); node.disabled = bool(e.get('disabled')) or pdis     # disabled parents disable the subtree
        index.setdefault((stub, node.guid), node); index.setdefault(('*', node.guid), node)
        for c in comps:     # cinematic_visibility_control, behaviour auto (the default): shown only while driven
            if LE.G.get(c.get('vtable'), '').endswith('/cinematic_visibility_control.vscript.import'):
                node.vis_beh = 'manual' if c.get('visibility_behavior') in (1, 'k_visibility_manual') else 'auto'
                if node.vis_beh == 'auto': node.auto_vis = True
        if any(LE.G.get(c.get('vtable'), '').endswith('/mp_hide_or_destroy_entity.vscript.import') for c in comps):
            node.disabled = True                  # multiplayer-only (e.g. mp_decloak_arwing): hidden in the story game
        for c in comps:
            script = LE.G.get(c.get('vtable'), '')
            if script.endswith('/camera.vscript.import'):        # fields at their default (70 degrees) are omitted
                node.camera = {'yfov': math.radians(float(c.get('vertical_fov') or 70.0)),
                               'znear': float(c.get('near_plane') or 5.0), 'zfar': float(c.get('far_plane') or 1e7)}
            if script.endswith('/cinematic_music_trigger.vscript.import') and c.get('id') and node.guid:
                MUSIC_TRIG[node.guid] = c['id']           # fired by a play_music script event
            if script.endswith('/socket_transform.vscript.import') and c.get('bone_name'):
                node.socket = c['bone_name']            # follows this bone of a model in its parent's prefab
            lk = os.path.basename(script).split('.')[0]
            if lk in LIGHT_DEF:
                f = dict(LIGHT_DEF[lk])
                for k, v in c.items():
                    if k in ('color', 'direction') and isinstance(v, dict): f[k] = [float(v.get(ax, f[k][i])) for i, ax in enumerate('xyz')]
                    elif k in f and v is not None and not isinstance(v, (dict, list)): f[k] = v   # null: the default
                    # (Macbeth Debrief To Area 6 / Prologue Part 1 have lights with power / temperature null)
                node.light = (lk, f)
            if lk == 'light_clip_volume': node.clip_box = True
            if lk in POST_COMPS and c.get('enabled') is not False and not node.disabled:
                fields = {k: v for k, v in c.items() if k != 'vtable' and not k.startswith(('$', '_')) and v is not None}
                cur = stats.setdefault('post', {}).get(lk)
                if cur is None or int(fields.get('priority') or 0) > int(cur.get('priority') or 0): stats['post'][lk] = fields
            if lk == 'cubemap_probe' and c.get('probe_data') and c.get('enabled') is not False:
                ip = LE.G.get(c['probe_data'])                 # the baked probe (*.ibl.import, see ibl_export.py)
                if ip: stats.setdefault('probes', []).append({'ibl': ip, 'priority': int(c.get('priority') or 0),
                                                             'distant': bool(c.get('distant_probe')), 'entity': node.name})
            if c.get('_model'):
                if c.get('enabled') is False: continue
                ma = LE.model_asset(c['_model']); glb = LE.mesh_glb(ma[1]) if ma else None
                if glb and os.path.exists(glb[:-len('.glb')] + '.cin.glb'):
                    glb = glb[:-len('.glb')] + '.cin.glb'    # the model's cinematic LOD (model_export.py)
                if not glb: stats['missing'] += 1; continue
                mats = dict(ma[2])
                for so in c.get('material_slot_overrides') or []:
                    if isinstance(so, dict) and so.get('slot_name') and so.get('material_instance'):
                        mats[so['slot_name']] = so['material_instance']
                m = CNode(c.get('component_name') or os.path.basename(ma[0])[:-len('.model')],
                          LE.vec(c.get('pivot_position'), 'xyz', 0.0), LE.quat(c.get('pivot_rotation')),
                          LE.vec(c.get('pivot_scale'), 'xyz', 1.0))
                m.model = glb; m.meta = {'model_asset': ma[0], 'materials': mats, 'uniform_overrides': LE.uniform_overrides(c)}; m.hidden = c.get('visible') is False
                for k in ('cast_shadows', 'cast_local_shadows'):     # model.vscript defaults: true (omitted when true)
                    if c.get(k) is False: m.meta[k] = False
                node.children.append(m); node.model_child = m; stats['placed'] += 1
            elif script == LE.PREFAB or script.endswith(STUB_PREFAB):
                if c.get('hide') or not c.get('level'): continue
                lp = LE.G.get(c['level'])
                if not lp or lp in stack or len(stack) > LE.MAX_DEPTH: continue
                sub = {}
                for o in c.get('prefab_overrides') or []:
                    if not isinstance(o, dict): continue
                    cg = (o.get('component') or {}).get('guid')
                    if cg and o.get('field_name'): sub.setdefault(cg, {})[o['field_name']] = LE.ov_value(o.get('value_storage'))
                for cg, f in ovs.items(): sub.setdefault(cg, {}).update(f)
                sid = c.get('stub_id') if script.endswith(STUB_PREFAB) and c.get('stub_id') else stub
                kids = level_nodes(lp, sub, stack + [lp], sid, node.disabled)
                for k in kids: k.from_prefab = True       # spawned by this entity's prefab component
                node.children += kids
        mc = getattr(node, 'model_child', None)
        if mc is not None:      # model_material_overrides on the same entity override the model's shadow casting
            for c in comps:
                if LE.G.get(c.get('vtable'), '').endswith('/model_material_overrides.vscript.import'):
                    for k in ('cast_shadows', 'cast_local_shadows'):
                        if c.get(k) is False: mc.meta[k] = False
                        elif c.get(k) is True: mc.meta.pop(k, None)
        for ch in e.get('children') or []:
            n = entity(ch, ovs, stack, stub, node.disabled)
            if n: node.children.append(n)
        if node.light:      # its light_clip_volume child: the box (local transform, unit cube) outside which it is dark
            cb = next((ch for ch in node.children if ch.clip_box), None)
            if cb is not None: node.light[1]['clip_box'] = [float(x) for x in LE.trs(cb.T, cb.R, cb.S).T.ravel()]
        return node
    def level_nodes(path, ovs, stack, stub, pdis=False):
        j = LE.level_json(path)
        if not j: return []
        return [n for o in j.get('segments', [{}])[0].get('exported_objects', []) for e in o.get('entities') or []
                for n in [entity(e, ovs, stack, stub, pdis)] if n]
    return level_nodes(level, {}, [level], ''), index

def prune(nodes, keep):
    """Drop subtrees with no model, camera or animated entity, and disabled entities no clip drives (a cinematic
    enables the disabled entities it animates, e.g. props with cinematic_visibility_control)."""
    out = []
    for n in nodes:
        n.children = prune(n.children, keep)
        if n.disabled and id(n) not in keep:
            # not driven: its own models go (model placements are child nodes without an entity GUID); it stays only
            # as a group for driven entities below it
            n.children = [c for c in n.children if c.guid is not None]
            n.model = None; n.camera = None; n.light = None
            if not n.children: continue
        if n.children or n.model or n.camera or n.light or id(n) in keep: out.append(n)
    return out


# ---- timelines ------------------------------------------------------------------------------------------------------
TIMING = {'k_timeline_timing_undefined': 0, 'k_timeline_timing_linear': 0, 'k_timeline_timing_cubic_bezier': 1,
          'k_timeline_timing_constant': 2, 'k_timeline_timing_ease_in': 3, 'k_timeline_timing_ease_out': 4,
          'k_timeline_timing_ease_in_out': 5}

def key_value(k, kind):
    """Keyframe value. Inline keyframes (in the .cinematic) leave out default fields: time 0, value 0 / false."""
    if kind == 'quat':
        q = k.get('vec4packed_value') or k.get('vec4f_value') or {}
        return [float(q.get(a, 0.0)) for a in 'xyzw']
    if kind == 'bool': return [1.0 if k.get('bool_value') else 0.0]
    return [float(k.get('float_value', k.get('int_value', 0.0)) or 0.0)]

class Curve:
    """One keyframed field. A key's timing applies from it to the next key: linear (also 'undefined', the default),
    cubic Bezier (Hermite, tangents in units per second), constant, ease in / out / in-out (power ease_power)."""
    def __init__(self, keys, kind='float'):
        keys = sorted(keys, key=lambda k: float(k.get('time', 0.0)))
        self.t = np.array([float(k.get('time', 0.0)) for k in keys])
        v = np.array([key_value(k, kind) for k in keys], np.float64)
        if kind == 'quat':                       # a key with every component omitted is all zero: identity
            v[np.linalg.norm(v, axis=1) < 1e-8] = [0.0, 0.0, 0.0, 1.0]
        self.v = continuous_quats(v) if kind == 'quat' else v
        self.kind = np.array([TIMING.get(k.get('timing'), 0) for k in keys])
        if kind == 'bool': self.kind[:] = 2
        self.pw = np.array([float(k.get('ease_power', 2.0) or 2.0) for k in keys])
        self.tin = np.array([float(k.get('tangent_in', 0.0)) for k in keys]); self.tout = np.array([float(k.get('tangent_out', 0.0)) for k in keys])
        self.quat = kind == 'quat'
    def __call__(self, t):
        t = np.asarray(t, np.float64); n = len(self.t)
        if n == 1: return np.repeat(self.v, len(t), 0)
        i = np.clip(np.searchsorted(self.t, t, 'right') - 1, 0, n - 2)
        t0, t1 = self.t[i], self.t[i + 1]; dt = np.maximum(t1 - t0, 1e-9)
        u = np.clip((t - t0) / dt, 0, 1); k = self.kind[i]; pw = self.pw[i]
        u = np.where(k == 3, u ** pw, np.where(k == 4, 1 - (1 - u) ** pw,
            np.where(k == 5, np.where(u < 0.5, 0.5 * (2 * u) ** pw, 1 - 0.5 * (2 - 2 * u) ** pw), u)))
        u = u[:, None]; v0, v1 = self.v[i], self.v[i + 1]
        out = v0 * (1 - u) + v1 * u
        if self.quat:                            # lerp of opposite-facing neighbours could pass through zero
            nrm = np.linalg.norm(out, axis=1, keepdims=True)
            out = np.where(nrm > 1e-8, out / np.maximum(nrm, 1e-8), v0)
        else:
            b = k == 1
            if b.any():
                h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
                herm = h00 * v0 + h10 * (dt * self.tout[i])[:, None] + h01 * v1 + h11 * (dt * self.tin[i + 1])[:, None]
                out[b] = herm[b]
        c = k == 2
        out[c] = v0[c]
        out[t < self.t[0]] = self.v[0]; out[t >= self.t[-1]] = self.v[-1]
        return out

def parse_tracks(tracks):
    """Timeline tracks -> {prop: Curve}; props: position.x/y/z, rotation, scale.x/y/z, vertical_fov, visible."""
    props = {}
    for t in tracks or []:
        if not t.get('keyframes') or t.get('entity_name'): continue
        comp, name = t.get('component_type'), t.get('target_name')
        el = (t.get('vector_element') or '').replace('k_timeline_vector_mask_', '')
        if comp == 'transform.vscript' and name in ('position', 'scale') and el in ('x', 'y', 'z'):
            props['%s.%s' % (name, el)] = Curve(t['keyframes'])
        elif comp == 'transform.vscript' and name == 'rotation':
            props['rotation'] = Curve(t['keyframes'], 'quat')
        elif comp == 'camera.vscript' and name == 'vertical_fov':
            props['vertical_fov'] = Curve(t['keyframes'])
        elif comp in ('model_material_overrides.vscript', 'model.vscript') and name == 'visible' and t.get('target_type') == 'k_timeline_target_field':
            props['visible'] = Curve(t['keyframes'], 'bool')
        elif comp.split('.')[0] in LIGHT_DEF and t.get('target_type') == 'k_timeline_target_field' and \
                (name if name != 'color' else 'color.' + el) in LIGHT_ANIM:
            props['L.' + (name if name != 'color' else 'color.' + el)] = Curve(t['keyframes'], 'bool' if name == 'enabled' else 'float')
        elif comp in ('model_material_overrides.vscript', 'model.vscript') and name in ('cast_shadows', 'cast_local_shadows') \
                and t.get('target_type') == 'k_timeline_target_field':
            props['M.' + name] = Curve(t['keyframes'], 'bool')             # per-shot shadow casting switches
        elif comp.split('.')[0] in LIGHT_DEF and name in ('cast_shadows', 'volumetric_fog_strength', 'shadow_outer_angle') \
                and t.get('target_type') == 'k_timeline_target_field':
            props['S.' + name] = Curve(t['keyframes'], 'bool' if name == 'cast_shadows' else 'float')
        elif comp == 'ui_box.vscript' and name == 'alpha':
            props['ui_alpha'] = Curve(t['keyframes'])          # full-screen fade box (temp_fadeout)
    return props

_TL = {}
def timeline(clip):
    """Props of a timeline clip: imported (*.timeline.fbx.import) or inline (tracks stored in the .cinematic)."""
    tl = clip.get('timeline') or {}
    imp = LE.G.get(tl.get('imported_data')) if tl.get('imported_data') else None
    if imp is None: return parse_tracks(tl.get('tracks'))
    if imp not in _TL:
        import vbin
        try: v = vbin.decode_file(os.path.join(LE.EXT[0], imp.lstrip('/')))[2][0]['value']
        except Exception: v = {}
        _TL[imp] = parse_tracks(v.get('tracks'))
    return _TL[imp]

_ANIM = {}
def granny(asset):
    """.animation asset path -> (granny animation dict, blendshape map {vector track index: name}) or None."""
    if asset not in _ANIM:
        import granny_anim as GA
        r = None
        try:
            j = json.load(open(os.path.join(LE.EXT[0], asset.lstrip('/')), encoding='utf-8'))
            src = LE.G.get(j['segments'][0]['exported_objects'][0]['src'])
            if src:
                v, anims = GA.load(os.path.join(LE.EXT[0], src.lstrip('/')))
                if anims:
                    r = (anims[0], {b['vector_track_index']: b['blendshape_name'] for b in v.get('blendshape_tracks') or []}, src)
        except Exception: r = None
        _ANIM[asset] = r
    return _ANIM[asset]


TOL = {'translation': 1e-3, 'rotation': 2e-5, 'scale': 1e-5, 'weights': 1e-4, None: 1e-5}   # abs. error per component

def reduce_keys(t, v, tol):
    """Indices of the keys to keep so that linear interpolation between them stays within tol (plus float32
    rounding) of every sampled value. Starts from the keys that differ from the line through their neighbours, then
    adds the worst sample of every segment that is still out of tolerance until none is."""
    n = len(t)
    if n <= 2: return np.arange(n)
    tol = tol + 4 * np.finfo(np.float32).eps * np.abs(v).max()
    u = ((t[1:-1] - t[:-2]) / (t[2:] - t[:-2]))[:, None]
    keep = np.zeros(n, bool); keep[0] = keep[-1] = True
    keep[1:-1] = (np.abs(v[:-2] * (1 - u) + v[2:] * u - v[1:-1]) > tol).any(1)
    for _ in range(64):
        k = np.flatnonzero(keep)
        err = np.zeros(n)
        for c in range(v.shape[1]): err = np.maximum(err, np.abs(np.interp(t, t[k], v[k, c]) - v[:, c]))
        bad = err > tol
        if not bad.any(): break
        seg = np.searchsorted(k, np.flatnonzero(bad), 'right')         # worst bad sample per segment
        worst = {}
        for i, sg in zip(np.flatnonzero(bad), seg):
            if sg not in worst or err[i] > err[worst[sg]]: worst[sg] = i
        keep[list(worst.values())] = True
    return np.flatnonzero(keep)


def shown(ts, ranges):
    """1 while any make-visible range is active (start inclusive, end exclusive), else 0."""
    m = np.zeros(len(ts))
    for a, b in ranges: m[(ts >= a - 1e-9) & (ts < b - 1e-9)] = 1
    return m


def held(ts, segs):
    """For each sample time: index of the segment in effect (latest started), or -1, and its source time."""
    idx = np.full(len(ts), -1); src = np.zeros(len(ts))
    for k, s in enumerate(segs):
        m = ts >= s['start'] - 1e-9
        idx[m] = k
        src[m] = np.minimum(ts[m], s['end']) - s['start'] + s['crop']
    return idx, src


# ---- export ---------------------------------------------------------------------------------------------------------
class CinOut(LE.Out):
    def __init__(self, out_path):
        super().__init__(out_path); self.idx = {}; self.bones = {}; self.cams = []; self.lights = []
    def emit(self, n):
        node = {'name': n.name}
        if any(abs(x) > 1e-9 for x in n.T): node['translation'] = [float(x) for x in n.T]
        if any(abs(a - b) > 1e-9 for a, b in zip(n.R, (0, 0, 0, 1))): node['rotation'] = [float(x) for x in n.R]
        if any(abs(x - 1) > 1e-9 for x in n.S): node['scale'] = [float(x) for x in n.S]
        self.g['nodes'].append(node); i = len(self.g['nodes']) - 1; self.idx[id(n)] = i
        kids = []
        if n.model:
            first = len(self.g['nodes'])
            kids += self.instance(n.model, n.meta['materials'], n.meta.get('uniform_overrides'))
            node['extras'] = {'model_asset': n.meta['model_asset']}
            for k in ('cast_shadows', 'cast_local_shadows'):           # sun / local-light shadow casting (default true)
                if n.meta.get(k) is False: node['extras'][k] = False
            if n.hidden: node['extras']['starts_hidden'] = True
            self.bones[id(n)] = {self.g['nodes'][j].get('name'): j for j in range(first, len(self.g['nodes']))}
        if n.guid: node.setdefault('extras', {})['entity_guid'] = n.guid
        if n.camera:
            cam = {'type': 'perspective', 'perspective': {'yfov': n.camera['yfov'], 'aspectRatio': 16 / 9,
                                                           'znear': n.camera['znear'], 'zfar': n.camera['zfar']}}
            self.g.setdefault('cameras', []).append(cam)
            self.g['nodes'].append({'name': n.name + '_camera', 'rotation': CAM_FIX, 'camera': len(self.g['cameras']) - 1})
            kids.append(len(self.g['nodes']) - 1); self.cams.append((id(n), len(self.g['cameras']) - 1))
        if n.light:
            kind, f = n.light; v = light_values(kind, f)
            L = {'name': n.name, 'type': 'directional' if kind == 'sun_light' else 'point' if kind == 'point_light' else 'spot',
                 'color': [float(x) for x in v['color']], 'intensity': float(v['intensity'])}
            if 'range' in v: L['range'] = float(v['range'])
            if 'outer' in v: L['spot'] = {'innerConeAngle': float(v['inner']), 'outerConeAngle': float(v['outer'])}
            L['extras'] = {'game_light': kind, 'intensity_unit': 'candela x 1e4 (scene units are cm)' if kind != 'sun_light' else 'lux',
                           **{k: (bool(x) if isinstance(x, bool) else x) for k, x in f.items()}}
            lights = self.g.setdefault('extensions', {}).setdefault('KHR_lights_punctual', {}).setdefault('lights', [])
            lights.append(L)
            rot = _quat_from_to([0, 0, -1], f['direction']) if kind == 'sun_light' else CAM_FIX
            self.g['nodes'].append({'name': n.name + '_light', 'rotation': rot,
                                    'extensions': {'KHR_lights_punctual': {'light': len(lights) - 1}}})
            kids.append(len(self.g['nodes']) - 1); self.lights.append((id(n), len(lights) - 1))
        kids += [self.emit(c) for c in n.children]
        if kids: self.g['nodes'][i]['children'] = kids
        return i


def attach_sockets(O, roots):
    """Socket entities (socket_transform) follow a bone of a model in their parent's prefab every tick: re-parent each
    socket's node under that bone's node, so what hangs off it (pilots, engine effects) moves with the animated model."""
    nodes = O.g['nodes']; done = 0
    def bone_in(n, bone, skip):
        if n is skip: return None
        b = O.bones.get(id(n), {}).get(bone)
        if b is not None: return b
        for c in n.children:
            r = bone_in(c, bone, skip)
            if r is not None: return r
        return None
    def walk(n, parent):
        nonlocal done
        for c in list(n.children): walk(c, n)
        if n.socket and parent is not None and id(n) in O.idx and id(parent) in O.idx:
            b = bone_in(parent, n.socket, n)
            if b is None: return
            si, pi = O.idx[id(n)], O.idx[id(parent)]
            kids = nodes[pi].get('children') or []
            if si in kids:
                kids.remove(si)
                if not kids: nodes[pi].pop('children', None)
                nodes[b].setdefault('children', []).append(si); done += 1
    for r in roots: walk(r, None)
    return done


_GLB_NODES = {}
def glb_node_names(path):
    """Node names of a model .glb (its skeleton), read from the GLB JSON chunk."""
    if path not in _GLB_NODES:
        names = set()
        try:
            with open(path, 'rb') as f:
                f.read(12); n = int.from_bytes(f.read(4), 'little'); f.read(4)
                names = {x.get('name') for x in json.loads(f.read(n)).get('nodes', [])}
        except Exception: pass
        _GLB_NODES[path] = names
    return _GLB_NODES[path]

def anim_target(node, ga):
    """The model an animation clip drives: of the entity's models (a ship entity carries hull, cockpit, shadow and a
    static stand-in), the one whose skeleton shares the most bones with the clip's tracks."""
    models = [ch for ch in node.children if ch.model] + ([node] if node.model else [])
    if not models: return None
    tracks = {tr['name'] for grp in ga[0]['track_groups'] for tr in grp['tracks']}
    return max(models, key=lambda m: (len(tracks & glb_node_names(m.model)), m is getattr(node, 'model_child', None)))


_KIND = {}
def clip_kind(c):
    v = c.get('vtable') or ''
    if v not in _KIND:
        import typedb
        _KIND[v] = KIND_OF.get(typedb.tname(typedb.get(v)) if v else '', 'other')
    return _KIND[v]


def collect(sc):
    """Flatten a scene's tracks -> list of (track, clip, kind, shot name), leaving out branches whose condition does
    not hold for the game state (STATE / defaults)."""
    out = []
    def walk(t, shot):
        # tracks and clips switched off in the editor (enabled: false; 'enabled' is omitted when true) do not play
        if t.get('enabled') is False or not cond_ok(t.get('new_condition')): return
        for c in t.get('clips') or []:
            if c.get('enabled') is not False and cond_ok(c.get('new_condition')): out.append((t, c, clip_kind(c), shot))
        for ch in t.get('children') or []: walk(ch, shot)
    for t in sc.get('tracks') or []: walk(t, t.get('display_name') or '')
    return out

def _grid(x):
    """Clip times are nanosecond integers off the frame grid by a hair (31866666668 ns for frame 956 at 30 fps =
    31.8666666667 s): snap within 1 us onto the 1/120 s grid, or a clip starting on a cut misses the cut's frame
    (Zoness Debrief: the camera cuts on frame 956, the characters' new clips started on 957 -> a pop)."""
    r = round(x * 120.0) / 120.0
    return r if abs(r - x) < 1e-6 else x

def clip_range(c, scene_end=None):
    start = _grid(ns(c, 'start_time')); crop = ns(c, 'crop_start_time'); dur = ns(c, 'duration')
    end = _grid(start + dur - crop) if dur else (scene_end if scene_end is not None else start)
    return start, end, crop


def scene_length(clips):
    """Where the scene ends: the later of its camera and its framerate clip (the Global clip that spans the scene).
    Other clips run past it and are cut there: crowd idle loops (Ending B Part 3: 109.9 s against 99.5), and the
    closing fade's fade-back-in, which belongs to whatever follows the cinematic (Ending A: camera and framerate end at
    44.6 s, the fade clears again by 49.6 s over a frozen last frame)."""
    ends = [clip_range(c)[1] for t, c, k, _ in clips
            if k == 'framerate' or (k == 'timeline' and re.search(r'cam', t.get('display_name') or '', re.I))]
    if not ends: ends = [clip_range(c)[1] for _, c, k, _ in clips]
    return max(ends + [0.0])

POST_TL = ('fog', 'bloom', 'ambient_occlusion', 'color_grading', 'presentation_adjustments', 'shadow_settings', 'depth_of_field')
def post_keys(sc, scene_end, fps):
    """Per-shot overrides of the post components (timeline field tracks on fog / bloom / ...): {comp: {field[.x]: [[t,
    value or None (= the stage's own value)], ...]}}. A clip holds from its start over duration + hold (zero-length clips:
    over their hold), keys interpolated linearly in clip time; later-starting clips win."""
    ts = np.arange(0.0, scene_end + 1e-9, 1.0 / fps); tracks = {}
    def walk(o):
        if isinstance(o, dict):
            for cl in o.get('clips') or []:
                st = (cl.get('start_time_ns') or 0) / 1e9; du = (cl.get('duration_ns') or 0) / 1e9
                ho = (cl.get('hold_duration_ns') or 0) / 1e9; cr = (cl.get('crop_start_ns') or 0) / 1e9
                for t in (cl.get('timeline') or {}).get('tracks') or []:
                    comp = (t.get('component_type') or '').split('.')[0]
                    if comp not in POST_TL or t.get('target_type') != 'k_timeline_target_field' or not t.get('keyframes'): continue
                    el = (t.get('vector_element') or '').replace('k_timeline_vector_mask_', '')
                    fld = t['target_name'] + ('.' + el if el in ('x', 'y', 'z', 'w') else '')
                    ks = sorted(((k.get('time') or 0.0), float(k.get('float_value', k.get('bool_value', k.get('int_value', 0))) or 0))
                                for k in t['keyframes'])
                    tracks.setdefault((comp, fld), []).append((st, st + du + ho, cr, du, ks))
            for ch in o.get('tracks') or []: walk(ch)
            for ch in o.get('children') or []: walk(ch)
    walk(sc)
    out = {}
    for (comp, fld), cls in tracks.items():
        vals = np.full(len(ts), np.nan)
        for st, en, cr, du, ks in sorted(cls, key=lambda c: c[0]):
            m = (ts >= st - 1e-6) & (ts < en - 1e-6)
            if not m.any(): continue
            src = np.minimum(ts[m] - st, du) + cr
            vals[m] = np.interp(src, [k[0] for k in ks], [k[1] for k in ks])
        keys = []; prev = 'start'
        for t, v in zip(ts, vals):
            v = None if np.isnan(v) else round(float(v), 5)
            if v != prev: keys.append([round(float(t), 4), v]); prev = v
        if any(k[1] is not None for k in keys): out.setdefault(comp, {})[fld] = keys
    return out


INSTANT_CLIPS = {'_vcinematic_clip_sfx_event_t', '_vcinematic_clip_event_t', '_vcinematic_clip_credits_page_t',
                 '_vcinematic_clip_script_event_t'}      # duration_authority 3: no length

def _clip_tname(c):
    import typedb
    v = c.get('vtable') or ''
    return typedb.tname(typedb.get(v)) if v else ''

def _intersect(a, b):
    return [(max(x0, y0), min(x1, y1)) for x0, x1 in a for y0, y1 in b if min(x1, y1) > max(x0, y0)]

def auto_visibility(cin, clips, index, roots, vis, snap, scene_end, stats):
    """The engine's cinematic auto visibility (vcinematics.impl.c, decompiled 2026-11-21: fns 0xb6885c0, 0xb688180,
    0xb6876e0, 0xb6835a0). An entity's behaviour is its own cinematic_visibility_control's, else the cinematic's
    visibility_behavior. At the start every stage entity is queued hidden; every frame, for each track whose bound
    entity is auto, that entity and its whole subtree are queued hidden, then visible if any clip of the track is
    active: start <= t < start + duration - crop_start - crop_duration + hold_start + hold_duration (instant clip
    types - events - never count). The queue then switches the components of each auto entity in it on or off, the
    entity's own only (manual children of a hidden parent stay visible). Applied here to each auto entity's model
    nodes, ANDed with any other visibility they have."""
    cin_auto = cin.get('visibility_behavior') in (0, 'k_visibility_auto')
    active = {}
    for t, c, kind, shot in clips:
        if _clip_tname(c) in INSTANT_CLIPS: continue
        g = (t.get('entity_ref') or {}).get('guid') or t.get('target_guid')
        node = index.get((t.get('stub_id') or '', g)) or index.get(('*', g))
        if node is None: continue
        st = _grid(ns(c, 'start_time'))
        L = ns(c, 'duration') - ns(c, 'crop_start_time') - ns(c, 'crop_duration') + ns(c, 'hold_start_time') + ns(c, 'hold_duration')
        if L <= 0: continue
        a, b = snap(st), snap(_grid(st + L))
        if b >= scene_end - 1e-6: b = scene_end + 1.0          # ends with the scene: inclusive
        active.setdefault(id(node), []).append((a, b))
    eff = lambda n: n.vis_beh == 'auto' if n.vis_beh else cin_auto
    n_hidden = n_part = 0
    dbg = os.environ.get('SF_AV_DEBUG')
    full = [(-1.0, scene_end + 1.0)]
    def walk(n, inherited, gate, path=()):
        # gate: ranges every model below must also be in - switching off an auto entity's components includes its
        # prefab component, so the content that prefab spawned goes with it, whatever its own behaviour (Aquas
        # Debrief: the starmap prefab under the auto 'starmap_cinematic__model_root' appears with its first clip)
        nonlocal n_hidden, n_part
        a = eff(n) if n.guid is not None else False
        mine = inherited + (active.get(id(n), []) if a else [])
        if dbg and re.search(dbg, n.name or ''):
            print('AV', ' > '.join(path + (n.name,)), 'beh', n.vis_beh, 'auto', a, 'own', active.get(id(n)), 'inherited', inherited[:6], 'gate', gate[:4])
        own = mine if a else full
        rs0 = own if gate is full else _intersect(own, gate)
        if a or gate is not full:
            for m in n.children:
                if m.guid is None and m.model:
                    rs = rs0
                    if any(x0 <= 1e-6 and x1 >= scene_end for x0, x1 in rs): continue      # shown throughout
                    if id(m) in vis: rs = _intersect(vis[id(m)][1], rs)
                    vis[id(m)] = (m, rs)
                    if rs: n_part += 1
                    else: n_hidden += 1
        for ch in n.children:
            if ch.guid is not None or not ch.model:      # entities, and groups between them
                g2 = rs0 if (a and getattr(ch, 'from_prefab', False)) else gate
                walk(ch, mine, g2, path + ((n.name or '') + ('*' if active.get(id(n)) and a else ''),))
    for r in roots: walk(r, [], full)
    stats['autovis'] = (cin_auto, n_hidden, n_part)


def cin_env_levels(stage, clips, scene_end):
    """Cinematic environment levels shown and hidden by script events (Ending B Part 3: show_part3_env at 0 and
    hide_part3_env at the first cut put the exterior, mountains, tower and parked fighters, outside the hangar door).
    The cinematic's own level holds them as manually spawned sub-levels (ending_b_cin.level: ending_b_<key>_cin_env)
    and a script graph (cin_env_visibility_<cinematic>) spawns / hides them by event name, show_<key>_env /
    hide_<key>_env. Matched by that naming, in the stage level's folder. A level only hidden (never shown in the
    scene) is not spawned. -> [(level path, (show, hide))]"""
    if not stage: return []
    ev = {}
    for t, c, kind, shot in clips:
        m = re.match(r'(show|hide)_(\w+?)_env$', (c.get('event_name') or '') if kind == 'script' else '')
        if m: ev.setdefault(m.group(2), {}).setdefault(m.group(1), []).append(clip_range(c, scene_end)[0])
    if not ev: return []
    folder = os.path.join(LE.EXT[0], stage.lstrip('/').rsplit('/', 1)[0])
    out = []
    for key, d in sorted(ev.items()):
        if not d.get('show'): continue
        fs = [f for f in os.listdir(folder) if f.endswith('_%s_cin_env.level' % key) and not f.startswith('._')]
        if len(fs) != 1: continue
        t0 = min(d['show']); t1 = min([x for x in d.get('hide', []) if x > t0] or [scene_end])
        out.append(('/' + os.path.relpath(os.path.join(folder, fs[0]), LE.EXT[0]), (t0, t1)))
    return out

def export_scene(cin_path, cin, si, sc, out_base, fps):
    stats = {'placed': 0, 'missing': 0, 'unbound': 0, 'channels': 0}
    level = LE.G.get((sc.get('stage') or {}).get('level'))
    roots, index = build_stage(level, stats) if level else ([], {})
    clips = collect(sc)
    scene_end = scene_length(clips)
    # bind timeline and animation clips to nodes
    tl_segs, an_segs, vis, shots, unbound = {}, {}, {}, [], set()
    for lp_, rng_ in cin_env_levels(level, clips, scene_end):
        er, _ = build_stage(lp_, stats)
        g_ = CNode('cin_env:' + os.path.basename(lp_)[:-len('.level')], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        g_.children = er; roots.append(g_); vis[id(g_)] = (g_, [rng_])
        stats.setdefault('cin_env', []).append([lp_, rng_[0], rng_[1]])
    _par = {}
    def _pw(nd, par):
        _par[id(nd)] = par
        for ch in nd.children: _pw(ch, nd)
    for r in roots: _pw(r, None)
    def under_socket(nd):
        a = _par.get(id(nd))
        while a is not None:
            if a.socket: return True
            a = _par.get(id(a))
        return False
    # camera cuts: clip boundaries that miss a cut by less than a frame (the data is full of them, e.g. a shot's
    # actors starting 1/60 s before its cut) are snapped onto it, else a frame pops at every such cut
    cuts = []
    for t, c, kind, shot in clips:
        if kind != 'timeline' or not ns(c, 'duration'): continue
        g = (t.get('entity_ref') or {}).get('guid') or t.get('target_guid')
        node = index.get((t.get('stub_id') or '', g)) or index.get(('*', g))
        if node is not None and node.camera: cuts.append(clip_range(c, scene_end)[0])   # a cut = a camera clip start
    cuts = sorted(set(round(x, 6) for x in cuts))
    def snap(x):
        k = min(cuts, key=lambda cb: abs(cb - x)) if cuts else None
        return k if k is not None and 0 < abs(k - x) <= 1.0 / 30 + 1e-6 else x
    # animation clip starts per entity: a zero-length transform clip starting with an animation clip is its offset
    # partner (Titania Outro: 'slippy Timeline' sets y 34 / z 9 as 'slippy Animation' starts with 'main' at -35 / 3)
    anim_starts = {}
    for t, c, kind, shot in clips:
        if kind == 'animation':
            anim_starts.setdefault((t.get('entity_ref') or {}).get('guid') or t.get('target_guid'), []).append(clip_range(c, scene_end)[0])
    for t, c, kind, shot in clips:
        if kind not in ('timeline', 'animation', 'visible'): continue
        if kind == 'timeline' and not timeline(c): continue        # lights, post-process, materials: not exported
        g = (t.get('entity_ref') or {}).get('guid') or t.get('target_guid')
        node = index.get((t.get('stub_id') or '', g)) or index.get(('*', g))
        if node is None: unbound.add(t.get('display_name')); continue
        # Zero-length timeline clips set their value at that moment and it holds (Ending B's pilots are reset to the
        # origin this way before an animation that carries their stage position) - except on entities riding a
        # socket, where they are leftover poses (they would park Fox 60 units behind his cockpit in End Campaign)
        paired = kind == 'timeline' and not ns(c, 'duration') and \
            any(abs(a_ - clip_range(c, scene_end)[0]) < 1e-3 for a_ in anim_starts.get(g, []))
        sock_pose = kind == 'timeline' and not ns(c, 'duration') and under_socket(node) and not paired
        if sock_pose and not any(k == 'visible' or k.startswith('L.') for k in timeline(c)): continue
        start, end, crop = clip_range(c, scene_end)
        hold = ns(c, 'hold_duration')
        # a zero-length clip's value applies over its hold (the rest of its shot), not to the end of the scene: an
        # idle pilot reset in Shot 230 would otherwise stay shown in Shot 240, on the spot where bill18 stands
        if kind == 'timeline' and not ns(c, 'duration') and hold and not paired: end = start + hold   # paired: holds with the pose
        if not node.camera:
            s2 = snap(start); crop += s2 - start; start = s2; end = snap(end)   # keep the source timing
        if kind == 'visible':
            vis.setdefault(id(node), (node, []))[1].append((start, end)); continue
        if kind == 'timeline' and node.camera: shots.append((start, end, shot))
        if kind == 'timeline':
            props = timeline(c)
            if sock_pose: props = {k: v for k, v in props.items() if k == 'visible' or k.startswith('L.')}
            # a visibility switch lasts for the clip plus its hold (the rest of its shot), then the entity's own
            # setting is back (Ending B shows the medals and hides spare pilots shot by shot this way)
            if props: tl_segs.setdefault(id(node), (node, []))[1].append({'start': start, 'end': end, 'crop': crop, 'props': props, 'vis_end': end if not ns(c, 'duration') else (snap(end + hold) if hold else end),
                                                                           # a hide on a clip paired with an animation lasts only its
                                                                           # hold (Ending B Part 3 Shot 215/220 hide Pepper / Slippy
                                                                           # for one shot, not to the end); a paired show keeps
                                                                           # holding (Prologue Part 3 Shot 170 shows Pigma's Arwing
                                                                           # for the rest of the scene)
                                                                           'v_end': snap(start + hold) if (paired and hold and 'visible' in props
                                                                                                           and float(props['visible']([[0.0]])[0, 0]) < 0.5) else None,
                                                                           'light_only': all(k.startswith('L.') for k in props),
                                                                           'zero': not ns(c, 'duration'),
                                                                           'imported': bool((c.get('timeline') or {}).get('imported_data'))})
        else:
            ga = granny(LE.G.get(c.get('animation'), ''))
            target = anim_target(node, ga) if ga is not None else None
            if target is None or ga is None: unbound.add(t.get('display_name')); continue
            an_segs.setdefault(id(target), (target, []))[1].append({'start': start, 'end': end, 'crop': crop, 'anim': ga,
                                                                   'global': shot == 'Global'})
    # entities that start disabled and are driven by the cinematic: shown only while one of their clips is active
    drivers = {}
    for d_ in (tl_segs, an_segs):
        for k, (n, segs) in d_.items(): drivers.setdefault(k, (n, []))[1].extend((sg['start'], sg['end']) for sg in segs if not sg.get('light_only'))
    for k, (n, ranges) in drivers.items():
        if n.disabled and k not in vis: vis[k] = (n, ranges)
    # models with visible = false: hidden by a constant-zero scale *animation* (a zero rest scale on a node holding a
    # skeleton makes Blender's glTF importer divide by zero building the armature)
    for n, segs in tl_segs.values():
        if any('visible' in sg['props'] for sg in segs):
            for ch in n.children:
                if ch.model and ch.hidden: ch.vis_driven = True; n.starts_hidden = True
    def hidden(n):
        if n.model and n.hidden and not getattr(n, 'vis_driven', False) and id(n) not in vis: vis[id(n)] = (n, [])
        for ch in n.children: hidden(ch)
    for r in roots: hidden(r)
    # cinematic auto visibility (the engine's rule, see auto_visibility): spare actors parked in the stage stay hidden
    auto_visibility(cin, clips, index, roots, vis, snap, scene_end, stats)
    roots = prune(roots, set(tl_segs) | set(an_segs) | set(vis))
    stats['unbound'] = len(unbound)
    if not roots: return None, stats, 'nothing to place'
    stats['shots'] = sorted(set(shots))
    STAGE_OF[(cin_path, sc.get('display_name'))] = level
    O = CinOut(out_base + '.glb')
    name = '%s__%s' % (os.path.basename(cin_path)[:-len('.cinematic')], sc.get('display_name') or 'scene%d' % si)
    O.finish(roots, name, {'cinematic': cin_path, 'scene': sc.get('display_name'), 'stage_level': level,
                           **({'probes': stats['probes']} if stats.get('probes') else {}),
                           **({'post': stats['post']} if stats.get('post') else {})})
    stats['sockets'] = attach_sockets(O, roots)
    g = O.g
    for k in ('accessors', 'bufferViews', 'meshes', 'materials'): g.setdefault(k, [])
    pk = post_keys(sc, scene_end, fps)
    if pk: g['scenes'][0].setdefault('extras', {})['post_keys'] = pk

    # sample times: regular grid + a key just before every clip boundary
    bounds = sorted({b for _, segs in list(tl_segs.values()) + list(an_segs.values()) for s in segs for b in (s['start'], s['end'])}
                    | {b for _, rs in vis.values() for r in rs for b in r})
    ts = np.unique(np.concatenate([np.arange(0, scene_end, 1.0 / fps), [scene_end],
                                   [b - CUT_EPS for b in bounds if b > CUT_EPS], bounds]).clip(0, scene_end))
    # Values are sampled at the exact times, but glTF stores key times as float32: each is rounded *down*, or a frame
    # drawn exactly on a cut would land just before the cut's key and blend in some of the previous shot
    # (float32(45.4) = 45.4000015)
    t32 = ts.astype(np.float32)
    up = t32.astype(np.float64) > ts
    t32[up] = np.nextafter(t32[up], np.float32(-np.inf))
    keep_t = np.r_[np.diff(t32) > 0, True]                # times that share a float32 value: keep the last
    ts, t32 = ts[keep_t], t32[keep_t]
    samplers, channels = [], []
    t_accs = {}                                        # kept key set -> time accessor (shared between channels)
    def channel(node_i, path, vals, typ, rest=None, pointer=None):
        vals = np.asarray(vals, np.float64)
        if rest is not None and np.allclose(vals, rest, atol=1e-5): return
        keep = reduce_keys(ts, vals, TOL.get(path, 1e-5))
        k = keep.tobytes()
        if k not in t_accs: t_accs[k] = add_accessor(g, O.bin, t32[keep].reshape(-1, 1), 'SCALAR', minmax=True)
        out = vals[keep]
        if path == 'weights': out = out.reshape(-1, 1)             # glTF: key-major, one value per target
        o = add_accessor(g, O.bin, out, typ)
        samplers.append({'input': t_accs[k], 'output': o, 'interpolation': 'LINEAR'})
        stats['keys'] = stats.get('keys', 0) + len(keep); stats['samples'] = stats.get('samples', 0) + len(ts)
        tgt = {'node': node_i, 'path': path} if pointer is None else {'path': 'pointer', 'extensions': {'KHR_animation_pointer': {'pointer': pointer}}}
        channels.append({'sampler': len(samplers) - 1, 'target': tgt}); stats['channels'] += 1

    fov_curves = {}
    lmap = dict(O.lights)
    # Timelines imported from Maya are baked in the stage frame (a pilot's root timeline repeats its ship's), so on an
    # entity riding a socket of a moving vehicle they are converted to its local frame: inverse(vehicle motion x the
    # fixed chain down to the entity's parent) x value. Parents are sampled first.
    parent = {}
    def _walk(nd, par):
        parent[id(nd)] = par
        for ch in nd.children: _walk(ch, nd)
    for r in roots: _walk(r, None)
    def depth(nd):
        d = 0
        while parent.get(id(nd)) is not None: nd = parent[id(nd)]; d += 1
        return d
    sampled = {}                                       # id(node) -> (T, R, S) arrays over ts
    shadow_keys = []                                   # (L light | N node, index, extras key, [[t, bool], ...])
    def stage_to_local(n):
        sk = parent.get(id(n))
        while sk is not None and not sk.socket: sk = parent.get(id(sk))
        if sk is None: return None
        veh = parent.get(id(sk))
        while veh is not None and id(veh) not in sampled: veh = parent.get(id(veh))
        if veh is None: return None
        chain = []; a = parent.get(id(n))
        while a is not None and a is not veh: chain.append(a); a = parent.get(id(a))
        F = np.eye(4)
        for a in reversed(chain): F = F @ LE.trs(a.T, a.R, a.S)
        VT, VR, VS = sampled[id(veh)]
        return [np.linalg.inv(LE.trs(VT[i], VR[i], VS[i]) @ F) for i in range(len(ts))]
    def mat_to_trs(M):
        S_ = np.linalg.norm(M[:3, :3], axis=0); R_ = M[:3, :3] / np.where(S_ == 0, 1, S_)[None, :]
        tr = R_[0, 0] + R_[1, 1] + R_[2, 2]
        if tr > 0:
            k = math.sqrt(tr + 1.0) * 2; q = [(R_[2, 1] - R_[1, 2]) / k, (R_[0, 2] - R_[2, 0]) / k, (R_[1, 0] - R_[0, 1]) / k, 0.25 * k]
        else:
            i = int(np.argmax([R_[0, 0], R_[1, 1], R_[2, 2]])); j, k_ = (i + 1) % 3, (i + 2) % 3
            k = math.sqrt(1.0 + R_[i, i] - R_[j, j] - R_[k_, k_]) * 2; q = [0.0] * 4
            q[i] = 0.25 * k; q[j] = (R_[j, i] + R_[i, j]) / k; q[k_] = (R_[k_, i] + R_[i, k_]) / k; q[3] = (R_[k_, j] - R_[j, k_]) / k
        return M[:3, 3], q, S_
    for key, (n, segs) in sorted(tl_segs.items(), key=lambda kv: depth(kv[1][0])):
        if key not in O.idx: continue
        segs.sort(key=lambda s: s['start'])
        ni = O.idx[key]
        cur = {'T': np.tile(n.T, (len(ts), 1)), 'R': np.tile(n.R, (len(ts), 1)), 'S': np.tile(n.S, (len(ts), 1))}
        for prop, (slot, col) in (('position.x', ('T', 0)), ('position.y', ('T', 1)), ('position.z', ('T', 2)),
                                  ('scale.x', ('S', 0)), ('scale.y', ('S', 1)), ('scale.z', ('S', 2)),
                                  ('rotation', ('R', None)), ('vertical_fov', ('F', None)), ('visible', ('V', None))):
            ps = [s for s in segs if prop in s['props']]
            if not ps: continue
            idx, src = held(ts, ps)
            vals = None
            for k, s in enumerate(ps):
                m = idx == k
                if slot == 'V' or s.get('zero'): m &= ts < ((s.get('v_end') or s['vis_end']) if slot == 'V' else s['vis_end']) - 1e-9   # end exclusive, like every clip
                # zero-length clips (per-shot set-ups, e.g. a light moved for one shot) also revert their transforms
                # after their hold: Shot 080 moves Ending B's 'Spot Light' next to the camera for that shot only
                if not m.any(): continue
                v = s['props'][prop](src[m])
                if slot in ('F', 'V'):
                    if vals is None: vals = np.full(len(ts), (math.degrees(n.camera['yfov']) if n.camera else 45.0) if slot == 'F' else (0.0 if getattr(n, 'starts_hidden', False) else 1.0))
                    vals[m] = v[:, 0]
                elif col is None: cur[slot][m] = v
                else: cur[slot][m, col] = v[:, 0]
            if slot == 'F' and vals is not None: fov_curves[key] = vals
            if slot == 'V' and vals is not None: cur['vis'] = vals
        lprops = sorted({k for sg in segs for k in sg['props'] if k.startswith('L.')})
        if n.light and lprops and key in lmap:
            # light fields per sample: each clip overrides over its span plus hold (its shot), then the entity's own
            kind, f = n.light; series = {}
            for prop in lprops:
                ps = [sg for sg in segs if prop in sg['props']]
                idx, src = held(ts, ps); fld = prop[2:]
                base = f['color']['xyz'.index(fld[-1])] if fld.startswith('color.') else float(f.get(fld, 0.0))
                vals = np.full(len(ts), float(base))
                for k, sg in enumerate(ps):
                    m = (idx == k) & (ts < sg['vis_end'] - 1e-9)
                    if m.any(): vals[m] = sg['props'][prop](src[m])[:, 0]
                series[fld] = vals
            outv = {'intensity': [], 'color': [], 'range': [], 'outer': [], 'inner': []}
            for i in range(len(ts)):
                f2 = dict(f); f2['color'] = list(f['color'])
                for fld, vals in series.items():
                    if fld.startswith('color.'): f2['color']['xyz'.index(fld[-1])] = vals[i]
                    elif fld == 'enabled': f2['enabled'] = bool(vals[i] > 0.5)
                    else: f2[fld] = float(vals[i])
                for k2, x in light_values(kind, f2).items(): outv[k2].append(x)
            ptr = '/extensions/KHR_lights_punctual/lights/%d/' % lmap[key]
            for k2, sub, typ in (('intensity', 'intensity', 'SCALAR'), ('color', 'color', 'VEC3'), ('range', 'range', 'SCALAR'),
                                 ('outer', 'spot/outerConeAngle', 'SCALAR'), ('inner', 'spot/innerConeAngle', 'SCALAR')):
                arr = np.array(outv[k2], float).reshape(len(ts), -1) if outv[k2] else None
                if arr is not None and np.ptp(arr, axis=0).max() > 1e-6: channel(None, None, arr, typ, pointer=ptr + sub)
        # shadow-casting switches (model / material overrides / lights): change points [[t, bool], ...] in extras
        for prop in ('M.cast_shadows', 'M.cast_local_shadows', 'S.cast_shadows', 'S.volumetric_fog_strength', 'S.shadow_outer_angle'):
            ps = [sg for sg in segs if prop in sg['props']]
            if not ps: continue
            mc = getattr(n, 'model_child', None)
            if prop[0] == 'S' and not n.light: continue
            if prop[0] == 'M' and mc is None: continue
            isb = prop not in ('S.volumetric_fog_strength', 'S.shadow_outer_angle')
            base = (bool(n.light[1].get('cast_shadows', False)) if isb else float(n.light[1].get(prop[2:], 0.0 if prop == 'S.shadow_outer_angle' else 1.0))) if prop[0] == 'S' \
                else mc.meta.get(prop[2:], True) is not False
            idx, src = held(ts, ps); vals = np.full(len(ts), float(base))
            for k, sg in enumerate(ps):
                m = (idx == k) & (ts < sg['vis_end'] - 1e-9)
                if m.any(): vals[m] = sg['props'][prop](src[m])[:, 0]
            v = vals > 0.5 if isb else np.round(vals, 5)
            ch = [0] + [int(i) + 1 for i in np.nonzero(v[1:] != v[:-1])[0]]
            keys = [[round(float(ts[i]), 4), bool(v[i]) if isb else float(v[i])] for i in ch]
            if len(keys) == 1 and keys[0][1] == base: continue
            if prop[0] == 'S' and key in lmap: shadow_keys.append(('L', lmap[key], prop[2:] + '_keys', keys))
            elif prop[0] == 'M' and id(mc) in O.idx: shadow_keys.append(('N', O.idx[id(mc)], prop[2:] + '_keys', keys))
        if any(sg['imported'] for sg in segs):
            conv = stage_to_local(n)
            if conv is not None:
                idx, _ = held(ts, segs)
                for i in np.nonzero([k >= 0 and segs[k]['imported'] for k in idx])[0]:
                    tt, rr, ss = mat_to_trs(conv[i] @ LE.trs(cur['T'][i], cur['R'][i], cur['S'][i]))
                    cur['T'][i] = tt; cur['R'][i] = rr; cur['S'][i] = ss
        cur['R'] = continuous_quats(cur['R'])
        sampled[key] = (cur['T'].copy(), cur['R'].copy(), cur['S'].copy())
        if key in vis: cur['S'] = cur['S'] * shown(ts, vis[key][1])[:, None]
        if 'vis' in cur: cur['S'] = cur['S'] * (cur['vis'] > 0.5)[:, None]
        channel(ni, 'translation', cur['T'], 'VEC3', rest=np.array(n.T))
        channel(ni, 'rotation', cur['R'], 'VEC4', rest=np.array(n.R))
        channel(ni, 'scale', cur['S'], 'VEC3', rest=np.array(n.S))
    for kind_, i_, ek, keys in shadow_keys:
        tgt = g['extensions']['KHR_lights_punctual']['lights'][i_] if kind_ == 'L' else g['nodes'][i_]
        tgt.setdefault('extras', {})[ek] = keys
    for key, (n, ranges) in vis.items():
        if key in tl_segs or key not in O.idx: continue
        channel(O.idx[key], 'scale', np.array(n.S)[None, :] * shown(ts, ranges)[:, None], 'VEC3', rest=np.array(n.S))
    for key, cam_i in O.cams:
        if key in fov_curves:
            channel(None, None, np.radians(fov_curves[key]).reshape(-1, 1), 'SCALAR', pointer='/cameras/%d/perspective/yfov' % cam_i)
    if any('extensions' in c['target'] for c in channels):
        g.setdefault('extensionsUsed', [])
        if 'KHR_animation_pointer' not in g['extensionsUsed']: g['extensionsUsed'].append('KHR_animation_pointer')

    for key, (n, segs) in an_segs.items():
        if key not in O.idx: continue
        segs.sort(key=lambda s: s['start'])
        bones = O.bones.get(key) or {}
        idx, src = held(ts, segs)
        tracks = {}                                    # bone node -> {path: values}
        morph = {}                                     # mesh node -> weights
        for k, s in enumerate(segs):
            m = idx == k
            if not m.any(): continue
            a, bs, _ = s['anim']; st = np.clip(src[m], 0, float(a['duration']) or 0.0)
            for grp in a['track_groups']:
                for tr in grp['tracks']:
                    bi = bones.get(tr['name'])
                    if bi is None: continue
                    nd = g['nodes'][bi]
                    rest = {'rotation': nd.get('rotation', [0, 0, 0, 1]), 'translation': nd.get('translation', [0, 0, 0]), 'scale': nd.get('scale', [1, 1, 1])}
                    d = tracks.setdefault(bi, {p: np.tile(r, (len(ts), 1)).astype(np.float64) for p, r in rest.items()})
                    if tr['orientation'] is not None: d['rotation'][m] = tr['orientation'].sample(st)
                    if tr['position'] is not None: d['translation'][m] = tr['position'].sample(st)
                    if tr['scale_shear'] is not None: d['scale'][m] = scale_from_ss(tr['scale_shear'].sample(st))
                if bs:
                    vt = grp.get('vector_tracks') or []
                    for mi, nm in bones.items():
                        node = g['nodes'][nm]
                        if 'mesh' not in node: continue
                        names = (g['meshes'][node['mesh']].get('extras') or {}).get('targetNames') or []
                        if not names: continue
                        w = morph.setdefault(nm, np.zeros((len(ts), len(names))))
                        for vi, bname in bs.items():
                            if vi < len(vt) and bname in names and vt[vi]['curve'] is not None:
                                w[m, names.index(bname)] = vt[vi]['curve'].sample(st)[:, 0]
        for bi, d in tracks.items():
            nd = g['nodes'][bi]
            channel(bi, 'rotation', continuous_quats(d['rotation']), 'VEC4', rest=np.array(nd.get('rotation', [0, 0, 0, 1])))
            channel(bi, 'translation', d['translation'], 'VEC3', rest=np.array(nd.get('translation', [0, 0, 0])))
            channel(bi, 'scale', d['scale'], 'VEC3', rest=np.array(nd.get('scale', [1, 1, 1])))
        for nm, w in morph.items():
            if w.any(): channel(nm, 'weights', w, 'SCALAR')        # rows = sample times, columns = targets
    if channels: g['animations'] = [{'name': name, 'samplers': samplers, 'channels': channels}]
    g['scenes'][0]['extras'].update({'duration': scene_end, 'fps': fps})
    used = set(g.get('extensionsUsed') or [])
    for m in g.get('materials', []): used.update((m.get('extensions') or {}).keys())
    if used: g['extensionsUsed'] = sorted(used)
    for k in ('accessors', 'bufferViews', 'meshes', 'materials'):
        if not g[k]: del g[k]
    write_glb(out_base + '.glb', g, O.bin)
    stats['bytes'] = os.path.getsize(out_base + '.glb'); stats['duration'] = round(scene_end, 3)
    stats['unbound_tracks'] = sorted(x for x in unbound if x)[:20]
    return name, stats, ''


def music_cue(t, mid, how):
    ev = MUSIC.get(mid) or ''
    d = sound_cue(t, ev or mid, 'music', AUDIO.get(ev.lower(), []) if ev else [])
    d['music'] = mid; d['source'] = how
    # the music track's placement (Wwise playlist): file time f plays at cue time + f + play_at, and only the trimmed
    # window [begin, duration + end] is heard. The hard ending: play_at -1.625 s, begin 1.709 s (= the entry cue).
    for f in d.get('files') or []:
        m = re.search(r'__(\d+)\.flac$', f)
        tm = MUSIC_TIMING.get(int(m.group(1))) if m else None
        if tm:
            pa, bt, et, du = tm
            d['play_at'] = round(pa, 6); d['trim'] = [round(bt, 6), round(du + et, 6)]
        break
    return d


# Story cinematics played during a mission are placed by the mission level (map_*.level, a cinematic.vscript component
# naming the .cinematic): the camera then looks at that level, not only at the cinematic's own stage. The sidecar names
# that level (map_glb, inside levels_out/) and the placing entity's transform (map_xform, engine space; the renderer
# draws the map through its inverse). Several maps for one cinematic: the shortest-named one (map_andross over
# map_andross_corridor); more than two maps = a generic shared clip (fades, letterbox bars): none.
_MISSION_MAPS = {}
def mission_map(cin_path):
    if not _MISSION_MAPS:
        _MISSION_MAPS[None] = None
        for r, _, fn in os.walk(os.path.join(LE.EXT[0], 'data')):
            if '/multiplayer' in r: continue
            for f in fn:
                if not (f.startswith('map_') and f.endswith('.level')): continue
                lp = os.path.join(r, f)
                try: j = json.load(open(lp))
                except Exception: continue
                rel = '/data' + lp.split('/data', 1)[1]
                def walk(e):
                    for c in e.get('components') or []:
                        cp = LE.G.get(c.get('cinematic')) if c.get('cinematic') else None
                        if cp and cp.endswith('.cinematic'):
                            x = {'position': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0], 'scale': [1.0, 1.0, 1.0]}
                            for c2 in e.get('components') or []:
                                if 'position' in c2 or 'rotation' in c2 or 'scale' in c2:
                                    if isinstance(c2.get('position'), dict): x['position'] = [float(c2['position'].get(k, 0.0)) for k in 'xyz']
                                    if isinstance(c2.get('rotation'), dict): x['rotation'] = [float(c2['rotation'].get(k, 0.0)) for k in 'xyzw'] if c2['rotation'] else x['rotation']
                                    if isinstance(c2.get('scale'), dict): x['scale'] = [float(c2['scale'].get(k, 1.0)) for k in 'xyz']
                            _MISSION_MAPS.setdefault(cp, []).append((rel, x))
                    for ch in e.get('children') or []: walk(ch)
                for sg in j.get('segments') or []:
                    for o in sg.get('exported_objects', []):
                        for e in o.get('entities') or []: walk(e)
    if '/cinematics/shared/' in cin_path: return None, None
    c = _MISSION_MAPS.get(cin_path) or []
    maps = sorted({m for m, _ in c}, key=len)
    if not maps or len(maps) > 2: return None, None
    m, x = next(t for t in c if t[0] == maps[0])
    return 'data' + m[len('/data'):] + '.glb', x

# Environment scripts fired by cinematic script events (destroy_environment, kill_lighting, ...): small script graphs
# whose string tables read "<target>.vscript world.get_all_components ... component.get_entity entity.destroy ... <event>"
# (cin_destroy_environment, cinematic_tag_destroyer, <scene>_env_manager). They destroy every entity, in the stage and
# the mission map, that carries a <target> component; a field the firing component sets and the script compares
# (destructible_tag) must match. env_destroys -> [{time, event, guids}] (sidecar 'destroy'); the renderer hides those
# entities and their subtrees from that time on.
STAGE_OF = {}                      # (cinematic, scene) -> its stage level (set when the scene glb is built)
_SCRIPT_STR = {}
def script_strings(script_path):
    """String table of a compiled script graph (*.vscript.import): opcode names, field names, event names."""
    if script_path not in _SCRIPT_STR:
        import base64
        out = []
        try:
            j = json.load(open(os.path.join(LE.EXT[0], script_path.lstrip('/'))))
            for sg in j.get('segments') or []:
                for o in sg.get('exported_objects', []):
                    st = o.get('strings')
                    if not st: continue
                    raw = base64.b64decode(st['data'])
                    if (st.get('compression_type') or '').endswith('lz4'):
                        import lz4.block
                        raw = lz4.block.decompress(raw, uncompressed_size=st['size'])
                    out += [x.decode('utf-8', 'replace') for x in raw.split(b'\0') if x]
        except Exception: pass
        _SCRIPT_STR[script_path] = out
    return _SCRIPT_STR[script_path]

def _stem(path): return os.path.basename(path or '').split('.')[0]

def level_entities(level_path, stack=()):
    """(guid, [components]) of every enabled entity of a level and, recursively, of the prefab levels it places."""
    j = LE.level_json(level_path)
    if not j or level_path in stack or len(stack) > 12: return
    def walk(e):
        if e.get('disabled'): return
        comps = [c for c in e.get('components') or [] if isinstance(c, dict)]
        yield e.get('guid'), comps, e.get('name')
        for c in comps:
            if LE.G.get(c.get('vtable')) == LE.PREFAB and c.get('level') and not c.get('hide'):
                lp = LE.G.get(c['level'])
                if lp: yield from level_entities(lp, stack + (level_path,))
        for ch in e.get('children') or []: yield from walk(ch)
    for sg in j.get('segments') or []:
        for o in sg.get('exported_objects', []):
            for e in o.get('entities') or []: yield from walk(e)

def env_destroys(clips, levels):
    """clips: collect() output; levels: level paths in play (stage, mission map). -> [{time, event, guids}]."""
    ents = {}; names = {}
    for lv in levels:
        for g, comps, nm in level_entities(lv): ents.setdefault(g, comps); names.setdefault(g, nm)
    out = []
    for t, c, kind, _ in clips:
        if kind != 'script': continue
        ev = c.get('event_name'); src = ents.get((t.get('entity_ref') or {}).get('guid'))
        if not ev or not src: continue
        guids = set()
        for sc_ in src:
            spath = LE.G.get(sc_.get('vtable')) or ''
            st = script_strings(spath) if spath.endswith('.vscript.import') else []
            hides = 'entity.destroy' in st or ('model.vscript' in st and 'visible' in st and 'hidden.component_set_mutable_by_field_ptr' in st)
            if ev not in st or not hides or 'world.get_all_components' not in st: continue   # destroy, or model visible = false
            # only single-purpose scripts: one event entry point (the names after 'created', 'tick') and one target
            # component type. Multi-event managers (macbeth_outro_*_env_manager: spawn / hide / kill_vfx in one graph)
            # would need their bytecode decoded per entry point: left alone.
            evs = st[st.index('tick') + 1:] if 'tick' in st else []
            if evs != [ev] or sum(x.endswith('.vscript') and x not in ('model.vscript', 'prefab.vscript', 'effect.vscript') for x in st) != 1: continue
            target = _stem(next((x for x in st if x.endswith('.vscript')), ''))
            if not target: continue
            keys = [k for k, v in sc_.items() if not k.startswith('$') and k != 'vtable' and k in st and isinstance(v, (str, int, float, bool))]
            for g, comps in ents.items():
                for tc in comps:
                    if _stem(LE.G.get(tc.get('vtable'))) == target and all(tc.get(k) == sc_.get(k) for k in keys):
                        guids.add(g); break
        if guids: out.append({'time': round(clip_range(c)[0], 4), 'event': ev, 'track': t.get('display_name'), 'guids': sorted(guids), 'names': sorted({str(names.get(g)) for g in guids})})
    return sorted(out, key=lambda x: x['time'])

def carried_destroys(cin, sc, mp):
    """Environment destroyed by earlier scenes of the same cinematic (Venom Ending Part 1 -> Part 2): gone at time 0."""
    scenes = [x for x in (cin.get('scenes') or []) if isinstance(x, dict)] if isinstance(cin, dict) else []
    if sc not in scenes: return []
    out = []
    for x in scenes[:scenes.index(sc)]:
        stg = LE.G.get((x.get('stage') or {}).get('level')) if isinstance(x.get('stage'), dict) else None
        lv = [l for l in (stg, '/' + mp[:-4] if mp else None) if l]
        out += [dict(e, time=0.0, carried_from=x.get('display_name')) for e in env_destroys(collect(x), lv)]
    return out

def sidecar(cin_path, cin, si, sc, name, out_base, shots=None, offset=0.0):
    """offset: where this scene starts within the whole cinematic (music started with the cinematic continues)."""
    clips = collect(sc)
    scene_end = scene_length(clips)
    mp = None
    if '/environments/multiplayer/' in cin_path:
        stem = os.path.basename(cin_path)[3:]
        for k in sorted(MP_MAPS, key=len, reverse=True):
            if stem.startswith(k + '_'): mp = 'data/eclipse/environments/multiplayer/' + MP_MAPS[k] + '.glb'; break
    mx = None
    if mp is None: mp, mx = mission_map(cin_path)
    d = {'cinematic': cin_path, 'scene': sc.get('display_name'), 'glb': os.path.basename(out_base) + '.glb',
         'map_glb': mp, 'map_xform': mx,
         'destroy': carried_destroys(cin, sc, mp) + env_destroys(clips, [x for x in (STAGE_OF.get((cin_path, sc.get('display_name'))), '/' + mp[:-4] if mp else None) if x]),
         'duration': round(scene_end, 4), 'shots': [], 'subtitles': [], 'sounds': [], 'make_visible': [],
         'framerate': [], 'script_events': []}
    # screen fades: ui_box alpha timelines on the black full-screen box; after a fade clip its final value holds
    # (clear after an opening fade-in, black after a closing fade-out)
    # Only the fade boxes themselves (temp_fadeout / fadeout / fade_to_black): captions, chyrons, letterbox bars, logos
    # and HUD panels animate ui_box alpha too (Ending B Part 3's long caption line would black out 59.6-63 s)
    def is_fade(t):
        nm = ((t.get('entity_ref') or {}).get('debug_description') or t.get('display_name') or '').split('.')[-1].lower()
        return 'fade' in nm
    fades = []
    for t, c, kind, shot in clips:
        if kind == 'timeline' and ns(c, 'duration') and is_fade(t):
            pr = timeline(c)
            if 'ui_alpha' in pr: fades.append(clip_range(c, scene_end) + (pr['ui_alpha'],))
    if fades:
        fades.sort(key=lambda f: f[0])
        ts = np.arange(0, scene_end + 1e-9, 1.0 / 30)
        a = np.zeros(len(ts))
        for start, end, crop, cv in fades:
            m = (ts >= start) & (ts < end)
            a[m] = np.clip(cv(ts[m] - start + crop)[:, 0], 0, 1)
            last = end - start + crop
            a[ts >= end] = float(np.clip(cv(np.array([last]))[0, 0], 0, 1))
        keep = np.r_[True, np.abs(np.diff(a)) > 1e-4] | np.r_[np.abs(np.diff(a)) > 1e-4, True]
        d['screen_fade'] = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(ts[keep], a[keep])]
    used = cond_vars(sc.get('tracks') or [], {})
    if used or sc.get('condition'):
        d['branches'] = {'state': {v: state_value(v, like) for v, like in sorted(used.items())},
                         'scene_condition': cond_text(sc.get('condition')) or None,
                         'note': 'alternate shots, lines and animations for other values are left out; export them with --set VAR=VALUE'}
    cams = []
    for t, c, kind, shot in clips:
        start, end, crop = clip_range(c, scene_end)
        if kind == 'subtitle':
            e = LOCS.get(c.get('subtitle')) or {}
            d['subtitles'].append({'start': round(start, 4), 'end': round(end, 4), 'hold': round(ns(c, 'hold_duration'), 4),
                                   'line_id': e.get('id'), 'speaker': e.get('speaker'), 'text': e.get('text', {}),
                                   'voice': VO.get((e.get('id') or '').lower(), {})})
        elif kind == 'sfx':
            ev = c.get('component_name') or ''
            d['sounds'].append(sound_cue(start, ev, t.get('display_name'), AUDIO.get(ev.lower(), [])))
        elif kind == 'visible':
            d['make_visible'].append({'start': round(start, 4), 'end': round(end, 4), 'track': t.get('display_name')})
        elif kind == 'framerate':
            d['framerate'].append({'start': round(start, 4), 'end': round(end, 4), 'rate': (c.get('framerate') or '').replace('k_vcinematic_framerate_', '')})
        elif kind == 'script':
            d['script_events'].append({'time': round(start, 4), 'event': c.get('event_name'), 'track': t.get('display_name')})
            mid = MUSIC_TRIG.get((t.get('entity_ref') or {}).get('guid'))
            if c.get('event_name') == 'play_music' and mid: d['sounds'].append(music_cue(start, mid, 'play_music event'))
    if cin_path in SCENE_MUSIC:                            # music the game starts together with this cinematic
        mid, how = SCENE_MUSIC[cin_path]
        d['sounds'].append(music_cue(-offset, mid, how))   # negative time: started in an earlier scene, already playing
    for start, end, shot in shots or []:                   # timeline clips on the camera entity, one per shot
        d['shots'].append({'start': round(start, 4), 'end': round(end, 4), 'name': shot})
    for k in ('subtitles', 'sounds', 'make_visible', 'framerate', 'script_events'):
        d[k].sort(key=lambda x: x.get('start', x.get('time', 0)))
    # the game's static mix level of every referenced file (sound / music / voice volume + its bus chain, in dB)
    files = set()
    for x in d['sounds']: files.update(x.get('files') or []); files.update((x.get('voice') or {}).values())
    for x in d['subtitles']: files.update((x.get('voice') or {}).values())
    d['gain_db'] = {f: GAIN[f] for f in sorted(files) if f in GAIN}
    with open(out_base + '.json', 'w', encoding='utf-8') as f: json.dump(d, f, ensure_ascii=False, indent=1)


_FLAC_LEN = {}
def flac_seconds(rel):
    """Length of an audio_out FLAC from its STREAMINFO block (0 if unreadable)."""
    if rel in _FLAC_LEN: return _FLAC_LEN[rel]
    sec = 0.0
    try:
        with open(os.path.join(AUDIO_DIR[0], rel), 'rb') as f: h = f.read(42)
        if h[:4] == b'fLaC':
            b = int.from_bytes(h[18:26], 'big')
            rate = b >> 44; total = b & ((1 << 36) - 1)
            sec = total / rate if rate else 0.0
    except Exception: pass
    _FLAC_LEN[rel] = sec
    return sec

def sound_cue(t, ev, track, files):
    """A sound cue: `files` = what the event plays; a voice line (files under vo/<language>/) gets
    `voice` = {language folder: file} instead, so a player picks one language. Events often share short layers
    (foley, stingers) with neighbouring events: the event's own files come first, longest first, so files[0] is its
    main sound."""
    vo = {f.split('/')[1]: f for f in files if f.startswith('vo/') and f.count('/') >= 2}
    other = [f for f in files if not f.startswith('vo/')]
    own = lambda f: os.path.basename(f).lower().startswith(ev.lower() + '__')
    other.sort(key=lambda f: (not own(f), -flac_seconds(f)))
    d = {'time': round(t, 4), 'event': ev, 'track': track, 'files': other}
    if vo: d['voice'] = vo
    return d


def safe_name(s):
    return ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in (s or '')).strip('_') or 'scene'

def job(a):
    cin_path, out_dir, fps, force, state = a
    STATE.clear(); STATE.update(state)
    rows = []
    try:
        cin = json.loads(open(os.path.join(LE.EXT[0], cin_path.lstrip('/')), 'rb').read().decode('utf-8', 'replace'))
        cin = cin['segments'][0]['exported_objects'][0]
        offset = 0.0
        for si, sc in enumerate(cin.get('scenes') or []):
            sc_off = offset
            if cond_ok(sc.get('condition')):               # alternate scenes (credits per route) do not add up
                offset += scene_length(collect(sc))
            base = os.path.join(out_dir, os.path.dirname(cin_path.lstrip('/')),
                                '%s__%s' % (os.path.basename(cin_path)[:-len('.cinematic')], safe_name(sc.get('display_name') or 'scene%d' % si)))
            os.makedirs(os.path.dirname(base), exist_ok=True)
            if os.path.exists(base + '.glb') and not force: rows.append((cin_path, si, base, None, 'exists')); continue
            try:
                name, st, note = export_scene(cin_path, cin, si, sc, base, fps)
                sidecar(cin_path, cin, si, sc, name, base, (st or {}).get('shots'), sc_off)
                rows.append((cin_path, si, base, st, note))
            except Exception:
                rows.append((cin_path, si, base, None, 'fail: ' + traceback.format_exc()[-800:]))
    except Exception:
        rows.append((cin_path, -1, '', None, 'fail: ' + traceback.format_exc()[-800:]))
    return rows


def init_music(ext):
    """Music: id -> Wwise event (music manager in global.level, event names from the Wwise project), and the music
    each cinematic starts with: explicit (unique_cases_cinematic_controller.music_event in the level that plays it)
    or, for mission debriefs and the story cinematics the briefing controller picks in code, by name."""
    import vbin
    names = {}
    def walk(o):
        if isinstance(o, dict):
            if o.get('$type') == '_vaudio_wwise_sound_event_info_t' and o.get('guid'): names[o['guid']] = o.get('name')
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    wp = os.path.join(ext, 'data', 'eclipse', 'audio', 'eclipse', 'eclipse.wproj.import')
    if os.path.exists(wp): walk(json.loads(json.dumps(vbin.decode_file(wp), default=str)))
    def entities(path, fn):
        j = LE.level_json(path)
        if not j: return
        def ent(e):
            for c in e.get('components') or []:
                if isinstance(c, dict): fn(e, LE.comp_fields(c, {}))
            for ch in e.get('children') or []: ent(ch)
        for o in j.get('segments', [{}])[0].get('exported_objects', []):
            for e in o.get('entities') or []: ent(e)
    def src(e, f):
        if f.get('event_id') and f.get('sound_event') and f['sound_event'] in names: MUSIC[f['event_id']] = names[f['sound_event']]
    entities('/data/eclipse/levels/global.level', src)
    cp = os.path.join(ext, 'data', 'eclipse', 'mission_briefings', 'mission_briefing_movie_player', 'scripts', 'mission_briefing_cinematic_controller.vscript.import')
    try:
        for en in json.load(open(cp))['segments'][0]['exported_objects'][0].get('enums') or []:
            cs = en.get('constants') or []
            if any('k_music_id' in (c.get('name') or '') for c in cs):
                MUSIC_ENUM[:] = [(c.get('name') or '').split('.')[-1] for c in sorted(cs, key=lambda c: c.get('value', 0))]
    except Exception: pass
    cins = {os.path.basename(p)[:-len('.cinematic')]: '/' + os.path.relpath(p, ext)
            for p in glob.glob(os.path.join(ext, 'data', '**', '*.cinematic'), recursive=True) if '/._' not in p}
    for p in glob.glob(os.path.join(ext, 'data', '**', '*.level'), recursive=True):
        if '/._' in p or b'"music_event"' not in open(p, 'rb').read(): continue
        found = {}
        def ctl(e, f):
            if f.get('music_event'): found['m'] = f['music_event']
            for v in f.values():
                q = LE.G.get(v) if isinstance(v, str) else None
                if q and q.endswith('.cinematic'): found['c'] = q
        entities('/' + os.path.relpath(p, ext), ctl)
        # prefab instances (e.g. Ending B's briefing_template) override the controller's music_event with the enum's
        # index and its cinematic with a handle: {field_name, value_storage} entries in the prefab's overrides
        def ovr(o):
            if isinstance(o, dict):
                fn_, vs = o.get('field_name'), o.get('value_storage') or {}
                if fn_ == 'music_event' and 'int_value' in vs and vs['int_value'] < len(MUSIC_ENUM): found.setdefault('m', MUSIC_ENUM[vs['int_value']])
                if fn_ == 'cinematic' and isinstance(vs.get('handle'), str) and (LE.G.get(vs['handle']) or '').endswith('.cinematic'):
                    found.setdefault('c', LE.G.get(vs['handle']))
                for v in o.values(): ovr(v)
            elif isinstance(o, list):
                for v in o: ovr(v)
        if MUSIC_ENUM: ovr(LE.level_json('/' + os.path.relpath(p, ext)) or {})
        stem = os.path.basename(p)[:-len('.level')]
        c = found.get('c') or cins.get(stem)
        if found.get('m') and c: SCENE_MUSIC[c] = (found['m'], 'music_event of ' + os.path.basename(p))
    for stem, c in cins.items():
        if c in SCENE_MUSIC: continue
        m = re.match(r'(.+)_debrief_to_(.+?)(_cin)?$', stem)
        if m:
            a, b = m.group(1), m.group(2)
            for mid in ('k_music_id_cine_%s_to_%s' % (a, b), 'k_music_id_cine_mb_%s_to_%s' % (a, b), 'k_music_id_cine_mb_mb_%s_to_%s' % (a, b)):
                if mid in MUSIC: SCENE_MUSIC[c] = (mid, 'inferred from the name'); break
        elif stem == 'ending_cin_b' and 'k_music_id_cine_hard_ending' in MUSIC:
            SCENE_MUSIC[c] = ('k_music_id_cine_hard_ending', 'inferred (ending A plays the easy ending)')
        elif stem == 'prologue' and 'k_music_id_cine_prologue' in MUSIC:
            SCENE_MUSIC[c] = ('k_music_id_cine_prologue', 'inferred from the name')


def init(ext, models, tex, root):
    LE.init(ext, models, tex)
    # subtitles: locs entries by GUID
    langs = {None: 'en-us'}
    for p in glob.glob(os.path.join(ext, 'data', 'eclipse', 'locs', '*.locs_strings')):
        try: objs = json.load(open(p, encoding='utf-8'))['segments'][0]['exported_objects']
        except Exception: continue
        for o in objs:
            if '$guid' not in o or 'id' not in o: continue
            attrs = {x.get('name'): x.get('string_value') for x in o.get('attributes') or []}
            text = {}
            for t in o.get('translations') or []:
                l = t.get('language')
                key = ('%s-%s' % (l['language'].replace('k_language_', ''), l['country'].replace('k_country_', ''))) if l else 'en-us'
                text[key] = t.get('text', '')
            LOCS[o['$guid']] = {'id': o['id'], 'speaker': attrs.get('vo.speaker'), 'text': text}
    # audio: Wwise event -> FLACs (audio_out-relative), voice line id -> {language: file}
    init_music(ext)
    AUDIO_DIR[0] = os.path.join(root, 'audio_out')
    plan = os.path.join(root, 'audio_plan.csv')
    try:
        import wwise
        banks = glob.glob(os.path.join(ext, 'data', 'eclipse', 'audio', 'eclipse', 'generatedsoundbanks', 'switch2', '**', '*.bnk'), recursive=True)
        sg = wwise.source_gains(banks) if banks else {}
        MUSIC_TIMING.update(wwise.music_track_timing(banks) if banks else {})
    except Exception: sg = {}
    if os.path.exists(plan):
        for r in csv.DictReader(open(plan, encoding='utf-8-sig')):
            if not r.get('flac'): continue
            if (r.get('source_id') or '').isdigit() and int(r['source_id']) in sg: GAIN[r['flac']] = sg[int(r['source_id'])]
            for ev in (r.get('events') or '').split(';'):
                if ev: AUDIO.setdefault(ev.lower(), []).append(r['flac'])     # voice lines: one file per language
            if r.get('line_id') and r['flac'].startswith('vo/'):
                VO.setdefault(r['line_id'].lower(), {})[r.get('lang') or 'neutral'] = r['flac']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('extracted'); ap.add_argument('models_out'); ap.add_argument('textures_out'); ap.add_argument('out')
    ap.add_argument('cinematics', nargs='*', help='cinematic paths (/data/....cinematic); default: all')
    ap.add_argument('--filter'); ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4); ap.add_argument('--force', action='store_true')
    ap.add_argument('--set', action='append', default=[], metavar='VAR=VALUE',
                    help='game state for branching cinematics (default: everyone alive, nothing damaged); repeatable')
    a = ap.parse_args()
    ext = os.path.abspath(a.extracted)
    if a.cinematics: cins = ['/' + p.lstrip('/') for p in a.cinematics]
    else:
        cins = sorted('/' + os.path.relpath(p, ext) for p in glob.glob(os.path.join(ext, 'data', '**', '*.cinematic'), recursive=True)
                      if not os.path.basename(p).startswith('._'))
        if a.filter: cins = [c for c in cins if a.filter in c]
    print('cinematics', len(cins), flush=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    state = {}
    for kv in a.set:
        k, _, v = kv.partition('=')
        state[k.strip()] = {'true': True, 'false': False}.get(v.strip().lower(), None)
        if state[k.strip()] is None: state[k.strip()] = int(v) if v.strip().lstrip('-').isdigit() else v.strip()
    jobs = [(c, os.path.abspath(a.out), a.fps, a.force, state) for c in cins]
    rows = []
    with ProcessPoolExecutor(a.j, initializer=init, initargs=(ext, os.path.abspath(a.models_out), os.path.abspath(a.textures_out), root)) as ex:
        for i, rs in enumerate(ex.map(job, jobs, chunksize=1), 1):
            for cin, si, base, st, note in rs:
                rows.append([cin, si, os.path.relpath(base, a.out) + '.glb' if base else '', (st or {}).get('duration', ''),
                             (st or {}).get('placed', ''), (st or {}).get('channels', ''), round((st or {}).get('bytes', 0) / 1e6, 1),
                             (st or {}).get('unbound', ''), note.split('\n')[0] if note else ''])
                if note.startswith('fail'): print(cin, si, note)
            if i % 10 == 0 or len(jobs) < 10: print(i, len(jobs), flush=True)
    if not a.cinematics and not a.filter:
        with open(os.path.join(a.out, '_index.csv'), 'w', encoding='utf-8', newline='') as f:
            w = csv.writer(f); w.writerow(['cinematic', 'scene', 'glb', 'duration_s', 'placed', 'channels', 'mb', 'unbound_tracks', 'note'])
            w.writerows(rows)
    for r in rows: print(r)


if __name__ == '__main__':
    main()
