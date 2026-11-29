import numpy as np
def clean_heading(h):
    # coarse heading may flip by 180; fix by choosing the branch closest to previous
    out = h.copy(); prev = None
    for i, v in enumerate(h):
        if np.isnan(v): continue
        if prev is not None:
            cands = [v, v + 180, v - 180]
            v = min(cands, key=lambda c: abs((c - prev + 180) % 360 - 180))
        out[i] = (v + 180) % 360 - 180; prev = out[i]
    return out
