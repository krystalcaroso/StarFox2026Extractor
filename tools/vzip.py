"""Reader for the VZIP-indexed data.zip used by Star Fox (2026), and the older index of Mario Kart Live: Home Circuit.

Star Fox: 'VZIP', u32 count, u32 pool size, count x 40-byte records {u32 name_off, u32 0x65ffffff, u64 offset,
u64 csize, u64 usize, u32 compressed (1 = 64 KiB linked LZ4 blocks), u32 fnv1a32(name)}, then the name pool.
Home Circuit (older): 'VZIP', u32 count, count x 288-byte records {char name[256], u64 offset, u64 csize, u64 usize,
u32 method (ZIP: 0 stored, 8 raw deflate), u32 hash}. Its base game stores plain paths as names, its update hex keys.
`self.format` is 'vzip' or 'vzip-old'; entries carry 'compressed' = 1 (LZ4), 8 (deflate) or 0.
"""
import struct, zlib, lz4.block

class VZip:
    def __init__(self, path):
        self.f = open(path, 'rb')
        hdr = self.f.read(20)
        assert hdr[:4] == b'VZIP'
        self.count = struct.unpack_from('<I', hdr, 4)[0]
        if self.count and struct.unpack_from('<I', hdr, 16)[0] != 0x65ffffff:
            self._read_old(); return
        self.format = 'vzip'
        self.f.seek(12)
        raw = self.f.read(self.count * 40)
        pool_start = 12 + self.count * 40
        recs = [struct.unpack_from('<IIQQQII', raw, i * 40) for i in range(self.count)]
        # read string pool (names are offsets relative to pool_start)
        maxoff = max(r[0] for r in recs)
        self.f.seek(pool_start)
        pool = self.f.read(maxoff + 64)
        self.entries = []
        for nameoff, _unk, off, cs, us, flag, h32 in recs:
            name = pool[nameoff:pool.index(b'\0', nameoff)].decode()
            self.entries.append(dict(name=name, offset=off, csize=cs, usize=us, compressed=flag, h32=h32))
        self.by_name = {e['name']: e for e in self.entries}

    def _read_old(self):
        self.format = 'vzip-old'
        self.f.seek(8); raw = self.f.read(self.count * 288)
        self.entries = []
        for i in range(self.count):
            r = raw[i * 288:(i + 1) * 288]
            off, cs, us, method, h = struct.unpack_from('<QQQII', r, 256)
            self.entries.append(dict(name=r[:256].split(b'\0')[0].decode(), offset=off, csize=cs, usize=us,
                                     compressed=method, h32=h))
        self.by_name = {e['name']: e for e in self.entries}

    def read(self, e):
        if isinstance(e, str):
            e = self.by_name[e]
        self.f.seek(e['offset'])
        b = self.f.read(e['csize'])
        if not e['compressed']:
            return b
        if e['compressed'] == 8:                 # older index: ZIP method 8, raw deflate
            out = zlib.decompress(b, -15)
            assert len(out) == e['usize'], (e, len(out))
            return out
        out = bytearray(); p = 0
        while p < len(b):
            cs = struct.unpack_from('<I', b, p)[0]; p += 4
            out += lz4.block.decompress(b[p:p + cs], uncompressed_size=min(0x10000, e['usize'] - len(out)),
                                        dict=bytes(out[-0x10000:]))
            p += cs
        assert len(out) == e['usize'], (e, len(out))
        return bytes(out)
