"""Set the outcome label of saved bridge logs: python3 label.py <log.npz> <s|f> [<log.npz> <s|f> ...]"""
import sys, numpy as np
a = sys.argv[1:]
for path, lab in zip(a[::2], a[1::2]):
    d = dict(np.load(path, allow_pickle=True)); d["label"] = np.array(lab)
    np.savez_compressed(path, **d); print(path, "->", lab)
