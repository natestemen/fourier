"""Two-color Grover powers, revival law and address-program witnesses."""
from math import acos, asin, comb, cos, pi, sin
import numpy as np


def walk(k, negative):
    signs = np.ones(k)
    signs[list(negative)] = -1
    u = np.ones(k)/np.sqrt(k)
    return (2*np.outer(u, u)-np.eye(k))*signs[None, :], u


def witness(k, d):
    if d % 2:
        return k//4
    return round(k*(1-sin(pi/(4*d)))/4)


def minus_law(state):
    """Random choice of alternating matching, then projection onto the minus state."""
    return abs(state-np.roll(state, -1))**2/4


def edge_rate(k, j, d):
    a = 1-4*j/k
    return sin(d*acos(a))**2/(k*(1-a*a))


def revival_time(k):
    return 2*round(pi*k/8)


def failure(k, j):
    x = j-k//4
    delta = revival_time(k)*asin(4*x/k)-pi*x
    return sin(delta/2)**2


def mean_failure(k):
    assert k % 4 == 0
    total = comb(2*k, k)
    weight = 1 << k
    answer = 0.
    for j in range(k//2+1):
        answer += weight/total*failure(k, j)
        weight = weight*(k-2*j)*(k-2*j-1)//(4*(j+1)**2)
    return answer
