# Rewrites a (split) GGUF, converting the bf16 hyper-connection matrices (blk.N.hc_{attn,ffn}_{up,down}.weight,
# output_hc_{up,down}.weight) to Q8_0 and copying every other tensor and all metadata byte for byte.
# Usage: python -I gguf_hc_q8.py <in-shard> <out-shard>   (run once per shard)
import re
import sys
sys.path.insert(0, r'D:\llm\src\llama-qc-latest\gguf-py')
import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q

PAT = re.compile(r'^(blk\.\d+\.hc_(attn|ffn)_(up|down)|output_hc_(up|down))\.weight$')

def convert(t):
    return PAT.match(t.name) and t.tensor_type == Q.BF16 and int(t.shape[0]) % 32 == 0

def main(src, dst):
    r = gguf.GGUFReader(src)
    # later split shards carry only split.* keys; GGUFWriter still needs an arch (it adds one harmless key)
    arch = r.fields['general.architecture'].contents() if 'general.architecture' in r.fields else sys.argv[3]
    w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, f.contents(), vt, sub_type=st)
    n_conv, saved = 0, 0
    for t in r.tensors:
        if convert(t):
            ne0, rows = int(t.shape[0]), int(np.prod([int(x) for x in t.shape[1:]]))
            qbytes = (rows, ne0 // 32 * 34)
            w.add_tensor_info(t.name, qbytes, np.dtype(np.uint8), rows * ne0 // 32 * 34, raw_dtype=Q.Q8_0)
            n_conv += 1
            saved += t.n_bytes - rows * ne0 // 32 * 34
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        if convert(t):
            f32 = gguf.quants.dequantize(t.data, Q.BF16).reshape(-1, int(t.shape[0]))
            w.write_tensor_data(gguf.quants.quantize(f32, Q.Q8_0), tensor_endianess=r.endianess)
        else:
            w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    w.close()
    print(f'{src}: {n_conv} tensors -> q8_0, {saved/2**20:.0f} MiB smaller')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
