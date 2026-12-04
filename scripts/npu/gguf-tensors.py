# Header-only GGUF tensor summary (works on partial downloads). Usage: python gguf-tensors.py FILE
import struct, sys, collections
sys.path.insert(0, 'D:/llm/src/llama-npu-latest/gguf-py')
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
f = open(sys.argv[1], 'rb')
def u32(): return struct.unpack('<I', f.read(4))[0]
def u64(): return struct.unpack('<Q', f.read(8))[0]
def s(): return f.read(u64()).decode('utf-8', 'replace')
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t == 8: return s()
    if t == 9:
        et = u32(); n = u64(); return [val(et) for _ in range(n)] if et in (8, 9) or n < 64 else (f.seek(SZ[et]*n, 1), f'<{n} items>')[1]
    fmt = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}[t]
    return struct.unpack(fmt, f.read(SZ[t]))[0]
assert f.read(4) == b'GGUF'; u32(); nt = u64(); nk = u64()
kv = {}
for _ in range(nk):
    k = s(); kv[k] = val(u32())
by = collections.defaultdict(lambda: [0, 0, set()]); tot = 0
for _ in range(nt):
    name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; ty = u32(); u64()
    n = 1
    for d in dims: n *= d
    bs, ts = GGML_QUANT_SIZES[T(ty)]; nb = n // bs * ts; tot += nb
    key = name.split('.', 2)[-1] if name.startswith('blk.') else name
    b = by[key]; b[0] += 1; b[1] += nb; b[2].add(T(ty).name + ('' if name.startswith('blk.') else str(dims)))
for k, (c, sz, ty) in sorted(by.items(), key=lambda x: -x[1][1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    print(f"{sz/1e9:7.2f} GB x{c:3d} {','.join(sorted(ty)):24s} {k}")
print(f"total {tot/1e9:.2f} GB")
for k, v in kv.items():
    if any(x in k for x in ('ple', 'hc', 'indexer', 'nextn', 'file_type', 'block_count')): print(k, '=', v)
