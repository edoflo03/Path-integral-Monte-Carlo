# %% 1. Oscillatore armonico 1D, unità hbar = m = omega = 1
import random
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import curve_fit
from scipy.special import eval_hermite, factorial

@njit
def setseed(seed):
    random.seed(seed)

@njit
def actionPBC(xi, a):
    N = len(xi)
    S = 0.0
    for j in range(N):
        S += (xi[(j+1) % N] - xi[j])**2 / (2*a) + a*xi[j]**2 / 2
    return S

@njit
def deltaSPBC(xi, j, dx, a):
    # Cambiano i due legami adiacenti e il solo potenziale in j.
    N = len(xi)
    x = xi[j]
    left, right = xi[(j-1) % N], xi[(j+1) % N]
    dK = dx * (2*x - left - right + dx) / a
    dV = a * dx * (x + dx/2)
    return dK + dV

# %% 2. Analogo di isingmetPBCall. Un passo MC = uno sweep di N proposte.
@njit
def qhometPBCall(xi, nequil, nmcs, a, L, stride=1):
    N = len(xi)
    if N < 2 or a <= 0 or L <= 0 or stride < 1 or nmcs < stride or nequil < 0:
        raise ValueError("Controlla i parametri della simulazione.")
    paths = np.empty((nmcs//stride, N))
    accepted = 0
    for i in range(nequil + nmcs):
        for j in range(N):
            dx = random.uniform(-L, L)
            dS = deltaSPBC(xi, j, dx, a)
            if dS <= 0 or random.random() < np.exp(-dS):
                xi[j] += dx
                if i >= nequil:
                    accepted += 1
        # Anche uno sweep con rifiuti contribuisce alla media.
        if i >= nequil and (i-nequil+1) % stride == 0:
            paths[(i-nequil+1)//stride - 1] = xi
    return xi, paths, accepted/(nmcs*N)

@njit
def corrPBC(paths):
    # r indica il cammino MC, j e j+k sono tempi euclidei sullo stesso cammino.
    M, N = paths.shape
    C = np.zeros(N//2 + 1)
    for r in range(M):
        for k in range(len(C)):
            for j in range(N):
                C[k] += paths[r, j] * paths[r, (j+k) % N]
    return C / (M*N)

# %% 3. Parametri e controllo della variazione locale ai bordi e al centro
N = 120
a = 0.1
beta = N*a
L = 0.65
nequil = 10000
nmcs = 600000
stride = 5
nblocks = 40
test = np.linspace(-1, 1, N)
for j in (0, N//2, N-1):
    trial = test.copy()
    trial[j] += 0.23
    assert np.isclose(actionPBC(trial, a) - actionPBC(test, a),
                      deltaSPBC(test, j, 0.23, a))

setseed(1)
xi = np.zeros(N, dtype=np.float64)
xf, paths, acc = qhometPBCall(xi, nequil, nmcs, a, L, stride)
print(f"β = {beta:g}   |   {len(paths)} cammini salvati   |   accettazione = {acc:.2%}")

# %% 4. Correlatore, energia del fondamentale e primo gap
tau = a*np.arange(N//2 + 1)
def periodic(t, A, gap):
    return A*(np.exp(-gap*t) + np.exp(-gap*(beta-t)))

def gapfit(C):
    mask = tau <= min(2.0, beta/2)
    pars, _ = curve_fit(periodic, tau[mask], C[mask], p0=(C[0], 1.0),
                        bounds=(0, np.inf))
    return pars

def jackknife(blocks, estimator):
    # Ricalcola la stima omettendo un blocco di sweep consecutivi alla volta.
    B = len(blocks)
    mean = blocks.mean(axis=0)
    samples = np.array([estimator((B*mean-b)/(B-1)) for b in blocks])
    err = np.sqrt((B-1)*samples.var(axis=0))
    return estimator(mean), err

blocks = np.split(paths, nblocks)
Cb = np.array([corrPBC(b) for b in blocks])
C = Cb.mean(axis=0)
dC = Cb.std(axis=0, ddof=1)/np.sqrt(nblocks)
assert np.isclose(C[0], np.mean(paths**2))
(A, gap), (_, dgap) = jackknife(Cb, gapfit)
E0 = C[0]  # viriale per il QHO, a bassa temperatura e nel limite continuo
print(f"E0 ≈ <x²> = {E0:.5f} ± {dC[0]:.5f}")
print(f"E1 − E0 dal fit di C = {gap:.5f} ± {dgap:.5f}")

# %% 5. Misura aggiuntiva per gli stati eccitati
# L'intervallo in x serve solo per l'istogramma, mai per limitare il moto.
xmax, nbins = 3.4, 68
edges = np.linspace(-xmax, xmax, nbins+1)
x = (edges[:-1] + edges[1:])/2
h = edges[1] - edges[0]
lag = 4
t = lag*a
nlev = 4

def pairs(b, lag, edges):
    y = np.roll(b, -lag, axis=1)
    counts = np.histogram2d(b.ravel(), y.ravel(), bins=(edges, edges))[0]
    # Reversibilità temporale e parità del potenziale
    counts = (counts + counts.T)/2
    counts = (counts + counts[::-1, ::-1])/2
    return counts / b.size

def modes(P, t, h, nlev):
    p = P.sum(axis=1)
    if np.any(p <= 0):
        raise ValueError("Bin vuoti. Riduci xmax o nbins, oppure aumenta nmcs.")
    K = P / np.sqrt(np.outer(p, p))
    w, v = np.linalg.eigh(K)
    w, v = w[::-1][:nlev], v[:, ::-1][:, :nlev]
    if np.any(w <= 0):
        raise ValueError("Riduci il numero di livelli o aumenta la statistica.")
    return -np.log(w/w[0])/t, v/np.sqrt(h)

assert 0 < lag < N//2
Pb = np.array([pairs(b, lag, edges) for b in blocks])
P = Pb.mean(axis=0)
gaps, psi = modes(P, t, h, nlev)
# Stessa omissione per C(0) e P, così si conserva la covarianza.
def energies(data):
    return data[0] + modes(data[1:].reshape(nbins, nbins), t, h, nlev)[0]

data = np.column_stack((Cb[:, 0], Pb.reshape(nblocks, -1)))
E, dE = jackknife(data, energies)
assert np.allclose(h*psi.T@psi, np.eye(nlev))

# %% 6. Solo per il confronto con la soluzione analitica nel continuo
n = np.arange(nlev)
exact = n + 0.5
def psi_exact(z, n):
    return (np.exp(-z**2/2)*eval_hermite(n, z)
            / (np.pi**0.25*np.sqrt(2.0**n * factorial(n))))

print(" n       E_MC ± err.stat.      E_esatta    |overlap|")
for i in n:
    overlap = h*np.dot(psi[:, i], psi_exact(x, i))
    if overlap < 0:  # il segno globale di un autovettore è arbitrario
        psi[:, i] *= -1
    print(f"{i:2d}     {E[i]:.5f} ± {dE[i]:.5f}       {exact[i]:.3f}       {abs(overlap):.5f}")

# %% 7. Grafici
blue, orange, ink = '#006F80', '#CA5021', '#183450'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelcolor': ink,
                     'axes.titlecolor': ink, 'axes.titleweight': 'bold',
                     'legend.frameon': False, 'text.usetex': False})

fig, axs = plt.subplots(1 + (nlev+1)//2, 2, figsize=(11, 3.25*(1+(nlev+1)//2)),
                        layout='constrained')
fig.suptitle(r'Oscillatore armonico 1D   |   $\hbar=m=\omega=1$',
             fontsize=16, color=ink, weight='bold')
for ax in axs.flat:
    ax.grid(axis='y', color='#dbe3eb', linewidth=0.7)
    ax.set_axisbelow(True)

ax = axs[0, 0]
ax.set_title('Correlatore euclideo', loc='left')
ax.errorbar(tau, C, yerr=dC, fmt='.', color=blue, capsize=2, label='Metropolis')
u = np.linspace(0, beta/2, 400)
ax.plot(u, periodic(u, A, gap), color=orange, label=fr'Fit $\Delta E={gap:.3f}$')
ax.set(xlabel=r'$\tau = k a$', ylabel=r'$C(\tau)$', xlim=(0, beta/2))
ax.legend()

ax = axs[0, 1]
ax.set_title('Spettro energetico', loc='left')
ax.hlines(exact, n-0.35, n+0.35, color=orange, lw=2, label='Esatto')
ax.errorbar(n, E, yerr=dE, color=blue, fmt='o', capsize=5, label='Metropolis')
ax.set(xticks=n, xlabel=r'$n$', ylabel=r'$E_n$', ylim=(0, nlev+0.15))
ax.legend(loc='upper left')

z = np.linspace(-xmax, xmax, 500)
for i, ax in enumerate(axs[1:].flat):
    if i >= nlev:
        ax.set_visible(False)
        continue
    ax.set_title(fr'Stato $n={i}$    ·    $E_{i}={E[i]:.3f}\pm{dE[i]:.3f}$', loc='left')
    ax.axhline(0, lw=0.7, color=ink)
    ax.plot(z, psi_exact(z, i), color=orange, lw=1.8, label='Esatta')
    ax.plot(x, psi[:, i], 'o', ms=3.6, color=blue, label='Metropolis')
    ax.set(xlabel=r'$x$', ylabel=fr'$\psi_{i}(x)$', xlim=(-xmax, xmax), ylim=(-0.85, 0.85))
    if i == 0:
        ax.legend(loc='lower center', ncol=2)
fig.savefig('QHO_risultati.png', dpi=180, bbox_inches='tight')
plt.show()
