"""Cuantiza IA_A.npz float32 a IA_A_int8.npz con el mismo esquema original:
matrices 2D -> int8 por fila + escala float32 por fila; tensores 1D -> float16."""
import numpy as np, os, sys

dir_a = sys.argv[1] if len(sys.argv) > 1 else '/workspace/IA_A'
P = np.load(os.path.join(dir_a, 'IA_A.npz'))
out = {}
for k in P.files:
    v = P[k]
    if v.ndim == 2:
        s = np.abs(v.astype(np.float32)).max(axis=1) / 127.0
        s[s == 0] = 1.0
        q = np.clip(np.round(v / s[:, None]), -127, 127).astype(np.int8)
        out[k + '|q'] = q
        out[k + '|s'] = s.astype(np.float32)
    else:
        out[k + '|fp16'] = v.astype(np.float16)
ruta = os.path.join(dir_a, 'IA_A_int8.npz')
np.savez(ruta, **out)
mb = os.path.getsize(ruta) / 1e6
mb32 = os.path.getsize(os.path.join(dir_a, 'IA_A.npz')) / 1e6
print(f'int8: {mb:.1f} MB (float32 {mb32:.1f} MB, x{mb32/mb:.1f} menos)')
print('matrices int8:', sum(1 for k in out if k.endswith('|q')), 'tensores fp16:', sum(1 for k in out if k.endswith('|fp16')))
