import numpy as np

def derive(z):
    with np.errstate(divide='ignore', invalid='ignore'):
        event = (z[..., 2] - z[..., 3]) / z[..., 0]
        nonevent = (z[..., 5] - z[..., 4]) / z[..., 1]
        ie = z[..., 6] / z[..., 0]
        ine = -z[..., 7] / z[..., 1]
        return np.stack([event + nonevent, event, nonevent, ie + ine, ie, ine], axis=-1)

def aggregate(weights, stats):
    out = np.empty((len(weights), 8, 6))
    flat = stats.reshape(len(stats), -1)
    for start in range(0, len(weights), 200):
        zz = np.asarray(weights[start:start + 200], dtype=np.float64) @ flat
        zz = zz.reshape(-1, 6, 8)
        val = derive(zz)
        out[start:start + len(zz), :6] = val
        out[start:start + len(zz), 6] = val.mean(axis=1)
        out[start:start + len(zz), 7] = derive(zz.sum(axis=1))
    return out
