"""Calibrate a noisy one-tableau decoder by physical permutation operations."""
import numpy as np

from .frame_resource import fourier_blocks, group_tables
from .one_sided import seed_column, seeds
from .strip_lift import tableaux


def polar(a):
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    return u @ vh, s


def decoder(n, strength=.29, skew=0., copy=False):
    """Isometry with coherent filtering, wrong labels and arbitrary garbage."""
    rng = np.random.default_rng(935+n)
    blocks = fourier_blocks(n)
    start = max(map(len, blocks.values()))**2
    dim = start + sum(len(b)**2 for b in blocks.values())
    result = {lam: np.zeros((len(b), dim, b.shape[2]), complex) for lam,b in blocks.items()}
    for k, (lam, b) in enumerate(blocks.items()):
        d = len(b)
        row = tableaux(lam).index(seeds(lam)[0])
        gaussian = rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d))
        u = np.linalg.qr(gaussian)[0]
        if copy:
            for i in range(d):
                result[lam][i, i*d:(i+1)*d] = b[i]
        else:
            singular = np.linspace(strength, .88, d)
            good = u @ np.diag(singular) @ u.conj().T
            bad = u @ np.diag(np.sqrt(1-singular**2)) @ u.conj().T
            phase = np.exp(1j*skew*(np.arange(d)-row))
            result[lam][:,:d] = np.einsum('pi,zj,ijg->pzg',np.diag(phase) @ good, u, b)
            other = list(result)[(k+1)%len(result)]
            result[other][0,start:start+d*d] = np.einsum(
                'pi,ijg->pjg',bad,b).reshape(d*d,-1)
        start += d*d
    return result


def comparison(trial, lam, b):
    """Matrix H for this shape directly from its definition."""
    row = tableaux(lam).index(seeds(lam)[0])
    amplitudes = np.einsum('pzg,ijg->pizj',trial[lam],b)
    return np.einsum('pizj,zj->pi',amplitudes,amplitudes[row,row].conj())/len(b)


def calibrate(trial, lam, mul, inv):
    """Projected block, with columns indexed by the displayed tableau."""
    row = tableaux(lam).index(seeds(lam)[0])
    a = trial[lam]
    size = len(inv)
    # Split |g> into all |x,y> with x y^{-1}=g. Test the row display,
    # replace it by the input p, reverse the trial and rejoin.
    split_seed = seed_column(lam)[mul[:,inv]]/np.sqrt(size)
    residual = a[row] @ split_seed
    out = np.einsum('pzx,zy->pxy',a.conj(),residual)
    return out[:,mul,np.arange(size)].sum(axis=2).T/np.sqrt(size)


def one_sided(n, trial):
    """Twirl with calibrated actions, split and take the polar."""
    mul, inv = group_tables(n)
    size = len(inv)
    split = np.eye(size)[mul] / np.sqrt(size)
    averaged = []
    for lam, a in trial.items():
        e, _ = polar(calibrate(trial,lam,mul,inv))
        acc = np.zeros_like(a)
        for g in range(size):
            rho = e.conj().T @ e[mul[inv[g]]]
            acc += np.einsum('pa,pzg->azg',rho.conj(),a[:,:,mul[g]])
        averaged.append(acc/size)
    projected = np.einsum('pzx,xyg->pzyg',np.concatenate(averaged),split)
    polar_map, s = polar(projected.reshape(-1,size))
    data = polar_map.reshape(len(projected),-1,size)
    cuts = np.cumsum(list(map(len,trial.values())))[:-1]
    return dict(zip(trial,np.split(data,cuts))),s
