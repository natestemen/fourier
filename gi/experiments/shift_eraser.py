"""Small coordinate reference for recovering a label and coherently erasing it.

No efficient general decoder or independent runtime proof is supplied here.
The C2 decoder is an actual reversible Hadamard-basis permutation, including
its deterministic fallback on the all-zero data-frequency string.
"""

from itertools import permutations, product
from math import sqrt

import numpy as np


def c2_erasure(t):
    """Compare the actual isometry with the formal sum in normalized Frobenius norm."""
    if type(t) is not int or not 1 <= t <= 5:
        raise ValueError("dense C2 reference requires 1 <= t <= 5")
    d = 1 << t
    # Indices (guess,mask,data,input). Each input column is a basis vector.
    tagged = np.zeros((2,d,d,d))
    for g, j, x in product(range(2),range(d),range(d)):
        tagged[g,j,x ^ (j if g else 0),x] = 1/sqrt(2*d)
    # Apply ordinary Walsh transforms separately on mask and data registers.
    h = np.array([[(-1)**((i & j).bit_count()%2)/sqrt(d)
                   for j in range(d)] for i in range(d)])
    def walsh(x):
        return np.einsum("aj,bk,gjki->gabi", h, h, x, optimize=True)
    fourier = walsh(tagged)
    corrected = np.zeros_like(fourier)
    wrong = np.zeros(2)
    for g, mask_freq, data_freq in product(range(2),range(d),range(d)):
        # Under V_g this mask frequency equals g * data_freq. Compute
        # predicted g to an ancilla, XOR into the old tag, then erase the
        # ancilla by recomputing from the untouched frequency registers.
        first = data_freq & -data_freq
        label = int(bool(first & mask_freq))
        piece = fourier[g,mask_freq,data_freq]
        wrong[g] += (label != g)*2*np.dot(piece,piece)/d
        corrected[g ^ label,mask_freq,data_freq] = piece
    output = walsh(corrected)
    ideal = np.zeros_like(tagged)
    for j, x in product(range(d), repeat=2):
        for g in range(2):
            ideal[0,j,x ^ (j if g else 0),x] += 1/sqrt(2*d)
    nonempty = ideal.copy()
    nonempty[:,0] = 0
    nonempty *= sqrt(d/(d-1))
    def norm2(x):
        return float(np.vdot(x,x).real/d)
    return dict(copies=t, conditional_error=wrong.tolist(),
                source_norm2=norm2(tagged), output_norm2=norm2(output),
                formal_norm2=norm2(ideal), formal_empty_mass=norm2(ideal[:,0]),
                formal_nonempty_norm2=norm2(nonempty),
                output_empty_mass=norm2(output[:,0]), residual_tag_mass=norm2(output[1]),
                error2=norm2(output-ideal), error2_nonempty=norm2(output-nonempty))


def check_s3_pairing():
    """Exact sparse columns for all independent shift states after odd parity.

    The retained c=0 base (x,y g) is uniform when (x,y) is uniform.
    Compare the c=1 branch with right wreath multiplication at c=0, and
    independently verify the action returning c=1 to c=0 is its inverse.
    """
    group = list(permutations(range(3)))
    units = tuple(range(3))
    def mul(x, y):
        return tuple(x[i] for i in y)
    def inv(x):
        return tuple(x.index(i) for i in units)
    def flip_branch(x, y, bit, g):
        k = inv(g)
        return (mul(x,k),mul(y,g),0) if bit else (mul(x,g),mul(y,k),1)
    cases = mismatches = 0
    for g in group:
        c0_base = set()
        for x, y in product(group, repeat=2):
            # Original branches for bit patterns (0,1) and (1,0).
            zero = (x,mul(y,g),0)
            one = (mul(x,g),y,1)
            c0_base.add(zero)
            mismatches += flip_branch(*zero, g) != one
            mismatches += flip_branch(*one, g) != zero
            cases += 1
        assert len(c0_base) == len(group)**2
    return dict(checked_pairs=cases, mismatch_count=mismatches,
                odd_probability_numerator=1, odd_probability_denominator=2)


def s3_pgm_erasure(t=2):
    """Physical, finite S3 reference with a noisy coherent tag decoder.

    K stores the square-root measurement outcome in orthogonal row blocks.
    The unitary [[0,K*],[K,I-KK*]] extends the isometry K from its clean source
    and is its own inverse. An explicit failure block covers ker(sum P_g).
    The dense decompositions here are not a scalable algorithm.
    """
    if type(t) is not int or not 1 <= t <= 2:
        raise ValueError("dense S3 reference requires one or two copies")
    group = list(permutations(range(3)))
    lookup = {x:i for i,x in enumerate(group)}
    count, q = len(group), 1 << t
    dim, source = count**t, (2*count)**t
    rows = np.arange(dim)
    coords = np.array(np.unravel_index(rows,(count,)*t))
    def mul(x,y):
        return tuple(x[i] for i in y)
    def inv(x):
        return tuple(x.index(i) for i in range(3))
    branch = []
    for g in group:
        right = np.array([lookup[mul(x,g)] for x in group])
        v = np.zeros((source,dim))
        for mask in range(q):
            out = coords.copy()
            for i in range(t):
                if mask >> i & 1:
                    out[i] = right[out[i]]
            v[mask*dim+np.ravel_multi_index(out,(count,)*t),rows] = 1/sqrt(q)
        branch.append(v)
    frame = sum(v@v.T for v in branch)
    values,vectors = np.linalg.eigh(frame)
    keep = values > 1e-10
    pos = vectors[:,keep]
    inverse_root = (pos / np.sqrt(values[keep])) @ pos.T
    kernel = np.eye(source) - pos @ pos.T
    k = np.vstack([*(v.T @ inverse_root for v in branch),kernel])
    # Bottom halves of the post-query vectors, with the (now subtracted)
    # original tag first. The exact reversed dilation returns the source part
    # k.T @ bottom and spectator garbage bottom - k @ k.T @ bottom.
    bottom = np.zeros((count,k.shape[0],dim))
    wrong = []
    for gi,(g,v) in enumerate(zip(group,branch)):
        y = k @ v
        right_part = y[gi*dim:(gi+1)*dim]
        wrong.append(1 - float(np.linalg.norm(right_part,"fro")**2/dim))
        for li,label in enumerate(group):
            sl = slice(li*dim,(li+1)*dim)
            residual = lookup[mul(g,inv(label))]
            bottom[residual,sl] += y[sl]/sqrt(count)
        bottom[gi,count*dim:] += y[count*dim:]/sqrt(count)
    top = k.T @ bottom
    garbage = bottom - k @ top
    target = sum(branch)/sqrt(count)
    def norm2(x):
        return float(np.vdot(x,x).real/dim)
    error2 = norm2(top[0]-target)+norm2(top[1:])+norm2(garbage)
    nonempty = target.copy()
    nonempty[:dim] = 0
    nonempty *= sqrt(q/(q-1))
    return dict(source_dimension=source, conditional_error=wrong,
                tag_decoder_isometry_error=float(np.linalg.norm(k.T@k-np.eye(source))),
                output_norm2=norm2(top)+norm2(garbage), formal_norm2=norm2(target),
                formal_nonempty_norm2=norm2(nonempty), empty_formal_mass=norm2(target[:dim]),
                erasure_error2=error2, cauchy_bound2=2*sum(wrong),
                leftover_garbage=norm2(garbage), residual_tag_mass=norm2(bottom[1:]))
