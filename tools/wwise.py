"""Minimal Wwise soundbank parser: v154 (Star Fox (2026)); v140 (Mario Kart Live: Home Circuit) for the parts the
exporters use (sections, objects, sounds, events, actions; music tracks via music_track_sources(version=140))."""
import struct

def fnv1_32(s):
    h = 0x811c9dc5
    for c in s.lower().encode():
        h = ((h * 0x01000193) & 0xffffffff) ^ c
    return h

def chunks(d):
    p = 0
    while p + 8 <= len(d):
        t, l = d[p:p + 4], struct.unpack_from('<I', d, p + 4)[0]
        yield t, p + 8, l
        p += 8 + l

def read_var(d, p):
    """Wwise 7-bit variable-length integer."""
    v = 0
    while True:
        b = d[p]; p += 1
        v = (v << 7) | (b & 0x7f)
        if not b & 0x80:
            return v, p

class Bank:
    def __init__(self, data):
        self.d = data
        self.id = None
        self.media = {}      # source id -> bytes (embedded)
        self.objects = {}    # object id -> (type, payload bytes after id)
        didx = []; data_off = None
        for t, o, l in chunks(data):
            if t == b'BKHD':
                self.version, self.id = struct.unpack_from('<II', data, o)
            elif t == b'DIDX':
                didx = [struct.unpack_from('<III', data, o + i) for i in range(0, l, 12)]
            elif t == b'DATA':
                data_off = o
            elif t == b'HIRC':
                n = struct.unpack_from('<I', data, o)[0]; p = o + 4
                for _ in range(n):
                    ty = data[p]; sz, oid = struct.unpack_from('<II', data, p + 1)
                    self.objects[oid] = (ty, data[p + 9:p + 5 + sz])
                    p += 5 + sz
        if data_off is not None:
            for mid, off, size in didx:
                self.media[mid] = data[data_off + off:data_off + off + size]

    # --- typed accessors -------------------------------------------------
    @staticmethod
    def sound_source(payload):
        plugin, stream = struct.unpack_from('<IB', payload, 0)
        sid, size = struct.unpack_from('<II', payload, 5)
        return dict(plugin=plugin, stream=stream, source=sid, size=size)

    @staticmethod
    def event_actions(payload):
        n, p = read_var(payload, 0)
        return list(struct.unpack_from('<%dI' % n, payload, p))

    @staticmethod
    def action_target(payload):
        atype, target = struct.unpack_from('<HI', payload, 0)
        return atype, target

    @staticmethod
    def music_track_sources(payload, version=None):
        # v154: u32 numSources, then AkBankSourceData (14 bytes) each (verified on all 287 tracks)
        # v140 (Mario Kart Live: Home Circuit): a u8 flags byte first (528 of 530 sources found in the media)
        o = 1 if version is not None and version <= 140 else 0
        n = struct.unpack_from('<I', payload, o)[0]
        out = []
        for i in range(n):
            plugin, stream, sid, size, bits = struct.unpack_from('<IBIIB', payload, o + 4 + i * 14)
            out.append(sid)
        return out

    # v140 (Home Circuit): offset of NodeBaseParams in each hierarchy object (sound: after its 14-byte source;
    # music nodes: after a u8 flags byte)
    _NB_OFF_140 = {2: 14, 5: 0, 6: 0, 7: 0, 9: 0, 10: 1, 12: 1, 13: 1}

    @staticmethod
    def parent_v140(ty, payload):
        """v140 directParentID of a sound / container / music node, else None. NodeBaseParams: u8 overrideFx, u8 numFx,
        [u8 bypass + numFx x 7 bytes], 3 flag bytes, u32 overrideBus, u32 parent. Checked on Home Circuit's banks: 5,586
        of 5,646 parents list the object back, 44 are roots (0); the other 16 are plugin sounds whose parent is elsewhere.
        (v154's child lists are read by `children`; this is for banks where that heuristic picks a switch-group list.)"""
        o = Bank._NB_OFF_140.get(ty)
        if o is None or len(payload) < o + 2: return None
        nfx = payload[o + 1]; o += 2 + (1 + 7 * nfx if nfx else 0) + 7
        return struct.unpack_from('<I', payload, o)[0] if len(payload) >= o + 4 else None

    def children(self, payload):
        """Heuristic: last 'u32 count + count known object ids' run in the payload."""
        best = []
        L = len(payload)
        for p in range(0, L - 4):
            n = struct.unpack_from('<I', payload, p)[0]
            if 0 < n <= 4096 and p + 4 + 4 * n <= L:
                ids = struct.unpack_from('<%dI' % n, payload, p + 4)
                if all(i in self.objects for i in ids):
                    best = list(ids)
        return best


def music_track_timing(bank_paths):
    """source id -> (play_at, begin_trim, end_trim, source_duration) in seconds, from the music tracks' playlists.
    v154 music track (HIRC type 11): u32 numSources + 14-byte source records, then the playlist; each entry holds the
    track id, the source id, two u32s and four doubles in ms: fPlayAt, fBeginTrimOffset, fEndTrimOffset, fSrcDuration.
    On the segment's timeline a file sample at time f plays at segment time f + play_at; only [begin_trim, duration +
    end_trim] of the file is heard (e.g. the hard ending: play_at -1.625, begin 1.7086 = the entry cue at 0.0836 s)."""
    out = {}
    for path in bank_paths:
        try: b = Bank(open(path, 'rb').read())
        except Exception: continue
        for oid, (ty, pl) in b.objects.items():
            if ty != 11: continue
            try: sids = Bank.music_track_sources(pl)
            except Exception: continue
            p0 = 4 + 14 * len(sids)
            for sid in sids:
                key = struct.pack('<I', sid); k = pl.find(key, p0)
                while k >= 0 and sid not in out:
                    if k + 44 <= len(pl):
                        pa, bt, et, du = struct.unpack_from('<4d', pl, k + 12)
                        if 0 < du < 1e8 and all(abs(x) < 1e8 for x in (pa, bt, et)) and 0 <= bt < du:
                            out[sid] = (pa / 1000.0, bt / 1000.0, et / 1000.0, du / 1000.0)
                    k = pl.find(key, k + 1)
    return out


# --- mixing levels ---------------------------------------------------------------------------------------------------
def _node_base(pl, p):
    """v154 NodeBaseParams at p -> (override bus id, parent id, {prop id: value}). Layout fitted on the game's banks:
    u8 overrideFx, u8 numFx, [u8 bypass, numFx x 6 bytes], u8 overrideMetadata, u8 numMetadata, numMetadata x 6 bytes,
    u32 overrideBus, u32 parent, u8 bits, u8 numProps, props ids, numProps x f32. Prop 0 = volume (dB)."""
    nfx = pl[p + 1]; p += 2
    if nfx: p += 1 + 6 * nfx
    nmd = pl[p + 1]; p += 2 + 6 * nmd
    bus, parent = struct.unpack_from('<II', pl, p); p += 9
    n = pl[p]; ids = list(pl[p + 1:p + 1 + n]); p += 1 + n
    return bus, parent, {i: struct.unpack_from('<f', pl, p + 4 * k)[0] for k, i in enumerate(ids)}

_NB_OFF = {2: 18, 5: 0, 6: 0, 7: 0, 9: 0, 10: 1, 12: 1, 13: 1}   # sound (after its 18-byte source), containers, music

def source_gains(bank_paths):
    """{source id: dB} - the static mix level of every sound / music source: its own volume and make-up gain plus its containers' and
    actor-mixers' up the hierarchy, plus its output bus and that bus's parents. (Runtime changes - states, RTPCs,
    ducking - are not included.)"""
    objs, owner, own = {}, {}, {}
    for f in bank_paths:
        b = Bank(open(f, 'rb').read())
        for k, v in b.objects.items():
            objs.setdefault(k, v)
            try:
                if v[0] == 2:                                                      # language banks: own sources
                    sid = b.sound_source(v[1])['source']; owner.setdefault(sid, k)
                    # the language banks reuse object ids with their own properties (English Pepper - CINE_ENDING_B_01:
                    # +1.9 dB make-up gain, Chinese: none): read the sound's own level from the bank holding the source
                    if sid not in own:
                        _b, _p, _pr = _node_base(v[1], _NB_OFF[2]); own[sid] = _pr.get(0, 0.0) + _pr.get(5, 0.0)
                elif v[0] == 11:
                    for sid in b.music_track_sources(v[1]): owner.setdefault(sid, k)
            except Exception: pass
    info = {}
    for oid, (ty, pl) in objs.items():
        try:
            if ty in _NB_OFF:
                # prop 0 = Volume, 5 = Make-Up Gain (v154; 6 = Priority, at 100 on every music node). Both add dB.
                # The voice lines carry +1.9 (sound) and +6.0 (actor-mixer) make-up gain: without it they sat 7.9 dB
                # too low against the music (checked on a game capture of Ending B Part 3)
                bus, parent, props = _node_base(pl, _NB_OFF[ty]); info[oid] = (bus, parent, props.get(0, 0.0) + props.get(5, 0.0))
            elif ty == 8:                                        # bus: parent, [device id on the master], props
                parent = struct.unpack_from('<I', pl, 0)[0]; p = 4 if parent else 8
                n = pl[p]; ids = list(pl[p + 1:p + 1 + n])
                props = {i: struct.unpack_from('<f', pl, p + 1 + n + 4 * k)[0] for k, i in enumerate(ids)}
                # bus: 0 = (voice) Volume, 4 = Bus Volume, 5 = Make-Up Gain (v154 order 0 Volume, 1 Pitch, 2 LPF, 3 HPF,
                # 4 BusVolume, 5 MakeUpGain, 6 Priority; prop 4 takes negative values on some buses, so it is not HPF)
                info[oid] = (None, parent, props.get(0, 0.0) + props.get(4, 0.0) + props.get(5, 0.0))
        except Exception: pass
    holder = type('H', (), {'objects': objs})()
    for oid, (ty, pl) in objs.items():                           # music tracks hang off their segment's child list
        if ty == 10 and oid in info:
            for c in Bank.children(holder, pl):
                if objs.get(c, (None,))[0] == 11: info.setdefault(c, (0, oid, 0.0))
    def bus_db(b, d=0):
        if not b or b not in info or d > 32: return 0.0
        return info[b][2] + bus_db(info[b][1], d + 1)
    def chain(o, d=0, bus=0):
        if o not in info or d > 64: return 0.0, bus
        b, par, v = info[o]
        if b and not bus: bus = b
        up, bus = chain(par, d + 1, bus) if par else (0.0, bus)
        return v + up, bus
    out = {}
    for sid, o in owner.items():
        g, b = chain(o)
        if sid in own and o in info and objs[o][0] == 2: g += own[sid] - info[o][2]      # this source's own sound object
        out[sid] = round(g + bus_db(b), 2)
    return out
