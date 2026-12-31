"""KZ rotations with two rectangular children and two individual letters."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, polar
from scipy.special import loggamma, expit
from . import box_channels as bc, box_decoder as bd, square_recoupling as sr
from .merge_hahn import phase as hahn_phase
from .frame_geometric import radial


def two_letters(p,r,t):
    """Ordinary permutations in the [A, B, x, y] coupling basis."""
    t=t+(0,)*(2*p-len(t))
    paths=[]
    for j in range(2*p):
        if (j+1<2*p and t[j+1]==t[j]) or t[j]==0:
            continue
        top=list(t)
        top[j]-=1
        for i in range(2*p):
            if (i+1<2*p and top[i+1]==top[i]) or top[i]==0:
                continue
            old=list(top)
            old[i]-=1
            if all(old[h]+old[-1-h]==2*r for h in range(p)):
                paths.append((i,j,top[i]-i-1,t[j]-j-1))
    n=len(paths)
    x=np.zeros((n,n))
    swap=np.zeros((n,n))
    for a,(i,j,u,v) in enumerate(paths):
        d=(u-r+p)/(p+r)
        for b,(k,l,w,z) in enumerate(paths):
            if a==b:
                swap[a,a]=1/(v-u)
                x[a,a]=d
            elif j==l:
                x[a,b]=np.sqrt(1-d*d)
            elif i==l and j==k:
                swap[a,b]=np.sqrt(1-(v-u)**-2)
    y=swap@(2*np.diag(np.diag(x))-x)@swap
    return paths,x,y


def cells(a):
    return [j-i for i,k in enumerate(a) for j in range(k)]


def parity(a):
    return sum(i*k for i,k in enumerate(a)) % 2


def h(g,x):
    return loggamma(1+1j*g*x).imag


def edge(g,a,x):
    angle = h(g,x)+sum(h(g,x-y+1)+h(g,x-y-1)-2*h(g,x-y) for y in cells(a))
    return np.exp(.5j*angle)


def complement(g,p,r,a):
    """Fork scalar to a determinant, squared."""
    b=bc._dual(bc._pad(a,p),r)
    angle=sum(h(g,r-x)-h(g,p+x) for x in cells(b))
    return np.exp(1j*angle)


def rank_one(p,r,a):
    """Right contents and the spectrum of their rank-one perturbation."""
    a=bc._pad(a,p)
    b=bc._dual(a,r)
    y=[b[i]-i for i in bc._increments(b)]
    z=[r-p-(a[i]-i) for i in bc._increments(a)]
    return y,z


def connection_angle(g,p,y,z,t):
    return h(g,p)+sum(h(g,t-x) for x in y)-sum(h(g,t-x) for x in z)


def incoming(g,p,r,a,b):
    """Squared scalar to rho, with either orientation of the split."""
    if a and a[0]>r:
        return incoming(g,p,r,b,a)
    base=bc._dual(bc._pad(a,p),r)
    k=next(i for i,x in enumerate(base) if x!=bc._pad(b,p)[i])
    t=base[k]-k
    y,z=rank_one(p,r,a)
    angle=connection_angle(g,p,y,z,t)
    factor=edge(g,(r,)*p,r)/edge(g,base,t)
    return complement(g,p,r,a)*(np.exp(1j*angle)*factor)**2


def associator(g,a,b):
    """KZ coefficient via the logistic clock, independently integrated."""
    cap=32.
    d=len(a)

    def rhs(t,x):
        w=expit(t)
        return (-1j*g*((1-w)*a-w*b)@x.reshape(d,d)).ravel()

    start=expm(1j*g*cap*a)
    res=solve_ivp(rhs,(-cap,cap),start.ravel(),method='DOP853',atol=1.e-13,rtol=2.e-12)
    if not res.success:
        raise RuntimeError(res.message)
    return expm(-1j*g*cap*b)@res.y[:,-1].reshape(d,d)


def associate_rank_one(g,p,r,a):
    y,z=rank_one(p,r,a)
    wt=[np.prod([t-q for q in z])/np.prod([t-q for q in y if q!=t])/p for t in y]
    u=np.sqrt(wt)
    return associator(g,-p*np.outer(u,u),np.diag(y))@u


def rectangle_pair(g,p,r,nu):
    """Square of the rectangular pair scalar, using the exterior connection."""
    total=r+p-1
    ys=[x+p-1-i for i,x in enumerate(bc._pad(nu,2*p)[p:])]
    product=np.prod([(-1)**y*hahn_phase(2*total,total,total,y,g) for y in ys])
    return product*complement(g,p,r,tuple(x-r for x in nu[:p]))**2


def first_mark(g,p,r,nu,i):
    """Right attachment from the selected rectangular predecessor."""
    u=nu[i]-i
    d=u-r+p
    z=d/(r+p)
    if d==r+p:
        result=1.
    else:
        proj=np.array([np.sqrt((1+z)/2),-np.sqrt((1-z)/2)])
        result=proj@associator(g,np.diag([-d,d]),(r+p)*np.outer(proj,proj))[:,0]
    return result*edge(g,nu,u)/edge(g,(r,)*p,r)


def second_frame(p,r,t):
    paths,x,y=two_letters(p,r,t)
    nu,orders=bd.labels(p,r,t)
    idx=[next(k for k,m in enumerate(paths) if m[:2]==o) for o in orders]
    ax=(np.eye(len(x))+x)/2
    by=(np.eye(len(y))+y)/2
    root=ax@by[:,idx]
    right=polar(root)[0]
    indices=idx.copy()
    for i,row in enumerate(paths):
        if row[1] not in [paths[j][1] for j in indices] and ax[i,i]>1.e-8:
            indices.append(i)
    left=ax[:,indices]/np.sqrt(np.diag(ax)[indices])[None,:]
    levels=np.array([paths[k][-1] for k in indices])
    return levels,left.T@by@left,right.T@left


def outgoing(g,p,r,t):
    """Return the common square and individual phases/matrix for two copies."""
    nu,orders=bd.labels(p,r,t)
    levels,proj,overlap=second_frame(p,r,t)
    left=associator(g,-np.diag(levels),(p+r)*proj)
    joint=overlap@left[:,:len(orders)]
    for col,(i,j) in enumerate(orders):
        u=list(nu)
        u[i]+=1
        v=levels[col]
        joint[:,col]*=(-1)**i*first_mark(g,p,r,nu,i)*edge(g,u,v)/edge(g,(r,)*p,r)
    return rectangle_pair(g,p,r,nu),joint


def ordinary(p,r):
    rho=bc.margin(p,r)
    inputs,outputs,real=sr.kernel(rho,rho,rho,rho)
    corrected=real.copy()
    for t,d in bc.outputs(p,r):
        rows=[i for i,y in enumerate(outputs) if y.t==t]
        change=polar(bd.young_overlap(p,r,t))[0]
        corrected[rows]=np.kron(change,change)@real[rows]

    def flip(a,b):
        v=np.zeros(sr.dim(rho))
        w=v.copy()
        v[sr._cat((),a,rho).reshape(sr.dim(a),-1)[0]]=sr.subduction(a,b,rho)[0][:,0]
        w[sr._cat((),b,rho).reshape(sr.dim(b),-1)[0]]=sr.subduction(b,a,rho)[0][:,0]
        m,n=sum(a),sum(b)
        return np.sign(w@sr.action((),rho,tuple(range(n,m+n))+tuple(range(n)))@v)
    for i,(a,b,c,d,*_) in enumerate(inputs):
        if b!=c:
            corrected[:,i]*=flip(a,b)*flip(a,c)
    return inputs,outputs,corrected


def compare(g,p,r,unitary=False):
    """Strip the predicted gauges off the integrated cell. Expect a permutation.

    With unitary=True the distance from the target is exactly the circuit
    approximation error, up to the integration accuracy.
    """
    inputs,outputs,cross=ordinary(p,r)
    hit=np.array([sum(x.omega) for x in inputs])
    energies=np.array([sum(cells(y.t)) for y in outputs])
    k=cross.T@np.diag(energies)@cross
    # A floating cutoff keeps powers in the high-time series out of int64.
    op=radial(hit,g*k,high=max(120.,8.*g*np.max(abs(energies))**2),order=24)
    data=cross@op
    for col,(a,b,c,d,*_) in enumerate(inputs):
        factor=incoming(g,p,r,a,b)
        factor*=incoming(g,p,r,a,c) if a==d else incoming(g,p,r,d,b)
        data[:,col]*=factor*(-1)**(parity(a)+parity(d))
    for t,d in bc.outputs(p,r):
        rows=[i for i,y in enumerate(outputs) if y.t==t]
        scalar,block=outgoing(g,p,r,t)
        if unitary:
            block=polar(block)[0]
        data[rows]=np.kron(block,block).conj().T@data[rows]/scalar*(-1)**parity(t)
    return inputs,outputs,data


def permutation(p,r,inputs,outputs):
    """Expected leading map, in the predecessor ordering of the KZ calculation."""
    from .merge_crystal import marked
    rows={}
    for row,(t,x,y) in enumerate(outputs):
        _,orders=bd.labels(p,r,t)
        rows[t, orders[x][1]+1, orders[y][1]+1]=row
    target=np.zeros((len(outputs),len(inputs)))
    for j,corner in enumerate(inputs):
        target[rows[marked(p,r,corner[:4])],j]=1
    return target
