"""Generator-level maps for the gap-shape proxy of the BBbar model (step B1 model code, point M3).

The gap modes B -> D(*) eta l nu and D(*) pi pi l nu are generated in release 08 with flat phase space
(Samples/dec/DECAY_BELLE2_rel08.DEC lines 379-388, 403-412, 4011-4023, 4038-4050). The Belle II recommended
model generates them through broad D** (dedicated decay files 1196708000/01, 1196700001-04 and the B+ ones
in basf2 decfiles/dec): B -> D0* / D1' l nu with LLSW 0.68 -0.2 0.3, D** -> D(*) eta / D(*) pi pi by phase
space. This script computes, with a numpy toy of both models, the ratio maps
    w(p*) = f_resonant(p*) / f_phase-space(p*)
of the lepton momentum p*_l and of the D+ momentum p*_D in the Upsilon(4S) frame, per mode (D or D*,
eta or pi pi) and light lepton, and writes them to Samples/dec/bbbar_gap_shape_maps.json. The densities
are normalized over the full generated phase space (no acceptance), so sum f_PHSP w = 1: the gap rate
stays with r_broad+gap and the maps move the shape only (decision M3: docs/details/BBBAR_MODEL.md, section 6.12;
record: docs/details/DECISIONS_LOG.md, M3).

Models (anti-B0 -> X+ l- nubar; the CP-conjugate and the B+ modes use the same maps):
  A   release 08: flat N-body phase space (4-body D(*) eta l nu, 5-body D(*) pi+ pi- l nu).
  B   the dedicated files, as EvtGen R02-00 generates them (code reading, 2026-12-01): m_X from a
      non-relativistic Breit-Wigner on [m0 - max_Dm, min(m0 + 15 Gamma, m_B - m_l)], redrawn below the
      D(*) eta / D(*) pi pi threshold (the D0*, D1' poles lie below the D(*) eta thresholds); the LLSW
      amplitude (basf2 generators/evtgen/models/src/EvtLLSWFF.cc, transcribed) shapes q2 and cos(theta_l)
      at fixed m_X; D(*) eta via D0* (D eta) and D1' (D* eta), D(*) pi pi 50/50 D0*/D1' (R(D*) note
      recommendation). D** masses and widths of the release-08 evt.pdl.
Approximations: massless-lepton helicity formulas (lepton mass in the kinematics only), no PHOTOS, D*
unpolarised, B momentum 0.34 GeV/c isotropic in the Upsilon(4S) frame. To be replaced by maps from the
recommended gap MC (to be provided by the analyst).

Run from the repository root: python3 scripts/mc_truth/gap_shape_toy.py [n_events_per_sample]
(numpy only; about 10 minutes for 200000).
"""
import sys
import json
import numpy as np

RNG = np.random.default_rng(20261201)
# masses: Samples/dec/evt_rel08.pdl lines 32, 37, 189, 191, 193, 382, 387, 450
MB, MDP, MDST, META, MPI, MPI0 = 5.27965, 1.86965, 2.01026, 0.547862, 0.13957039, 0.1349768
ML = {'e': 0.51099895e-3, 'mu': 0.10565837}
# (mass, width, maxDm): rel08 evt_rel08.pdl lines 392, 402; luna/main evt.pdl lines 385-388, 395-398
PDL = {'rel08': {'D0s': (2.349, 0.221, 0.7), 'D1p': (2.427, 0.384, 1.0)},
       'luna': {'D0s': (2.343, 0.229, 0.7), 'D1p': (2.412, 0.314, 1.0)}}
PB_Y4S = 0.34
BG_LAB = 0.2835


def pcm(M, m1, m2):
    a = (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2)
    return np.sqrt(np.clip(a, 0, None)) / (2 * M)


def rand_dirs(n):
    c = RNG.uniform(-1, 1, n)
    s = np.sqrt(1 - c * c)
    f = RNG.uniform(0, 2 * np.pi, n)
    return np.stack([s * np.cos(f), s * np.sin(f), c], axis=1)


def boost(p4, b):
    """boost four-vectors p4 (n, ..., 4) by velocity b (n, 3) (from rest frame to frame where it moves with b)."""
    b2 = np.sum(b * b, axis=1)
    g = 1 / np.sqrt(1 - b2)
    shape = (-1,) + (1,) * (p4.ndim - 2)
    bb = b.reshape(shape + (3,))
    g_ = g.reshape(shape)
    b2_ = b2.reshape(shape)
    bp = np.sum(p4[..., 1:] * bb, axis=-1)
    gam2 = np.where(b2_ > 0, (g_ - 1) / np.where(b2_ > 0, b2_, 1), 0)
    out = np.empty_like(p4)
    out[..., 0] = g_ * (p4[..., 0] + bp)
    out[..., 1:] = p4[..., 1:] + (gam2 * bp + g_ * p4[..., 0])[..., None] * bb
    return out


def genbod(M, masses):
    """Raubold-Lynch N-body phase space.  M: (n,) parent masses; masses: list of k arrays/scalars (n,).
    Returns p4 (n, k, 4) in the parent rest frame, weight w (n,), and the GENBOD upper bound wmax (n,)."""
    n = len(M)
    k = len(masses)
    m = [np.broadcast_to(np.asarray(x, float), (n,)) for x in masses]
    msum = np.cumsum(np.stack(m, 1), axis=1)  # msum[:, i] = sum_{j<=i} m_j
    T = M - msum[:, -1]
    r = np.sort(RNG.uniform(0, 1, (n, k - 2)), axis=1) if k > 2 else np.zeros((n, 0))
    Mi = [m[0]]
    for i in range(1, k - 1):
        Mi.append(msum[:, i] + r[:, i - 1] * T)
    Mi.append(M)
    w = np.ones(n)
    wmax = np.ones(n)
    ps = []
    for i in range(1, k):
        p = pcm(Mi[i], Mi[i - 1], m[i])
        ps.append(p)
        w *= p
        wmax *= pcm(M - (msum[:, -1] - msum[:, i]), msum[:, i - 1], m[i])
    p4 = np.zeros((n, k, 4))
    d = rand_dirs(n)
    p = ps[0]
    p4[:, 0, 1:] = p[:, None] * d
    p4[:, 0, 0] = np.sqrt(p ** 2 + m[0] ** 2)
    p4[:, 1, 1:] = -p[:, None] * d
    p4[:, 1, 0] = np.sqrt(p ** 2 + m[1] ** 2)
    for i in range(2, k):
        p = ps[i - 1]
        d = rand_dirs(n)
        Esub = np.sqrt(p ** 2 + Mi[i - 1] ** 2)
        bsub = (p / Esub)[:, None] * d
        p4[:, :i] = boost(p4[:, :i], bsub)
        p4[:, i, 1:] = -p[:, None] * d
        p4[:, i, 0] = np.sqrt(p ** 2 + m[i] ** 2)
    return p4, w, wmax


def two_body(M, m1, m2):
    n = len(M)
    p = pcm(M, m1, m2)
    d = rand_dirs(n)
    a = np.zeros((n, 4)); b = np.zeros((n, 4))
    a[:, 1:] = p[:, None] * d; a[:, 0] = np.sqrt(p ** 2 + m1 ** 2)
    b[:, 1:] = -p[:, None] * d; b[:, 0] = np.sqrt(p ** 2 + m2 ** 2)
    return a, b


def flat_ps(M, masses, n):
    """unweighted flat phase space by accept-reject (GENBOD bound); M scalar or (n,) array."""
    out = np.zeros((n, len(masses), 4))
    Mfull = np.broadcast_to(np.asarray(M, float), (n,)).copy()
    mfull = [np.broadcast_to(np.asarray(x, float), (n,)).copy() for x in masses]
    todo = np.arange(n)
    while len(todo):
        p4, w, wmax = genbod(Mfull[todo], [x[todo] for x in mfull])
        acc = RNG.uniform(0, 1, len(todo)) * wmax < w
        out[todo[acc]] = p4[acc]
        todo = todo[~acc]
    return out


def mass2(p):
    return p[..., 0] ** 2 - np.sum(p[..., 1:] ** 2, axis=-1)


def cauchy_mx(n, m0, g, dm, thr, hi):
    """EvtAbsLineShape::getRandMass on [m0-dm, hi], rerolled below thr (equivalent: truncated at max(thr, m0-dm))."""
    lo = max(thr, m0 - dm)
    F = lambda x: np.arctan(2 * (x - m0) / g)
    u = RNG.uniform(F(lo), F(hi), n)
    return m0 + 0.5 * g * np.tan(u)


# ---------------- LLSW broad form factors (basf2 EvtLLSWFF.cc lines 19-33, 53-96, 162-284) -------------
def llsw_ff(kind, w, mX, zeta1, zetap, z1):
    mb_, mc_, L, Ls = 4.2, 1.4, 0.40, 0.76
    ec, eb = 1 / (2 * mc_), 1 / (2 * mb_)
    z = zeta1 * (1 + (w - 1) * zetap)
    m = MB
    if kind == 'D0s':
        gp = ec * (2 * (w - 1) * z1 * z - 3 * z * (w * Ls - L) / (w + 1)) \
            - eb * ((Ls * (2 * w + 1) - L * (w + 2)) / (w + 1) * z - 2 * (w - 1) * z1 * z)
        gm = z
        fp = ((m + mX) * gp - (m - mX) * gm) / (2 * np.sqrt(mX * m))
        return dict(fp=fp)
    gV1 = (w - 1) * z + ec * (w * Ls - L) * z - eb * ((Ls * (2 * w + 1) - L * (w + 2)) * z - 2 * (w * w - 1) * z1 * z)
    gV2 = 2 * ec * z1 * z
    gV3 = eb * ((Ls * (2 * w + 1) - L * (w + 2)) / (w + 1) * z - 2 * (w - 1) * z1 * z) - z \
        - ec * ((w * Ls - L) / (w + 1) * z + 2 * z1 * z)
    gA = eb * (2 * (w - 1) * z1 * z - (Ls * (2 * w + 1) - L * (w + 2)) / (w + 1) * z) + z + ec * ((w * Ls - L) / (w + 1) * z)
    a1 = np.sqrt(mX * m) / (mX + m) * gV1
    a2 = -(mX + m) * (gV3 + mX / m * gV2) / (2 * np.sqrt(mX * m))
    v = 0.5 * (mX + m) / np.sqrt(mX * m) * gA
    return dict(a1=a1, a2=a2, v=v)


def me2(kind, q2, mX, cth, ffpar):
    """|M|^2 (massless lepton) for anti-B -> X l- nubar, cth = cos angle of l- w.r.t. the W direction in the W frame.
    Helicity amplitudes of the EvtSemiLeptonicScalar/VectorAmp form factors (V-A, b -> c: H- dominant)."""
    if ffpar is None:
        return np.ones_like(q2)
    w = (MB ** 2 + mX ** 2 - q2) / (2 * MB * mX)
    p = pcm(MB, mX, np.sqrt(np.clip(q2, 1e-12, None)))
    f = llsw_ff(kind, w, mX, *ffpar)
    s2 = 1 - cth ** 2
    if kind == 'D0s':
        H0sq = (2 * MB * p * f['fp']) ** 2 / q2
        return q2 * 2 * s2 * H0sq
    Hp = (MB + mX) * f['a1'] - 2 * MB * p / (MB + mX) * f['v']
    Hm = (MB + mX) * f['a1'] + 2 * MB * p / (MB + mX) * f['v']
    H0 = ((MB ** 2 - mX ** 2 - q2) * (MB + mX) * f['a1'] - 4 * MB ** 2 * p ** 2 / (MB + mX) * f['a2']) / (2 * mX * np.sqrt(q2))
    return q2 * ((1 - cth) ** 2 * Hp ** 2 + (1 + cth) ** 2 * Hm ** 2 + 2 * s2 * H0 ** 2)


def cos_theta_l(pl, pnu, pX):
    W = pl + pnu
    bW = W[:, 1:] / W[:, 0:1]
    plW = boost(pl[:, None, :], -bW)[:, 0]
    dW = W[:, 1:] / np.linalg.norm(W[:, 1:], axis=1, keepdims=True)
    return np.sum(plW[:, 1:] * dW, axis=1) / np.linalg.norm(plW[:, 1:], axis=1)


def gen_semilep(n, lep, mX_sampler, kind, ffpar, reroll_mx, memax):
    """anti-B -> X l nu at rest.
    reroll_mx=False (EvtGen-like, EvtDecayAmp.cpp lines 45-129 + EvtGenKine::PhaseSpace, which returns
    UNWEIGHTED flat phase space at fixed masses): m_X fixed per event; each try = one unweighted flat
    3-body point, accepted with prob |M|^2/memax; after 10000 rejected tries the last one is kept.
    reroll_mx=True: joint accept-reject on Cauchy(m_X) x weighted PS x |M|^2, m_X redrawn on rejection."""
    ml = ML[lep]
    mX = mX_sampler(n)
    out = np.zeros((n, 3, 4)); outmx = mX.copy()
    tries = np.zeros(n, int)
    todo = np.arange(n)
    n_exhausted = 0
    n_over = 0
    while len(todo):
        mx = mX[todo]
        k = len(todo)
        if reroll_mx:
            p4, wps, _ = genbod(np.full(k, MB), [np.full(k, ml), np.zeros(k), mx])
            pw = wps / GLOBAL_WPS[lep]
        else:
            p4 = flat_ps(MB, [np.full(k, ml), np.zeros(k), mx], k)
            pw = np.ones(k)
        q2 = mass2(p4[:, 0] + p4[:, 1])
        cth = cos_theta_l(p4[:, 0], p4[:, 1], p4[:, 2])
        me = me2(kind, q2, mx, cth, ffpar)
        prob = pw * (me / memax(mx))
        n_over += int(np.sum(prob > 1))
        tries[todo] += 1
        acc = RNG.uniform(0, 1, k) < prob
        ex = (~acc) & (tries[todo] >= 10000) if not reroll_mx else np.zeros(k, bool)
        keep = acc | ex
        n_exhausted += int(np.sum(ex))
        out[todo[keep]] = p4[keep]
        outmx[todo[keep]] = mx[keep]
        rest = todo[~keep]
        if reroll_mx and len(rest):
            mX[rest] = mX_sampler(len(rest))
        todo = rest
    return out, outmx, dict(exhausted=n_exhausted, over=n_over, mean_tries=float(tries.mean()))


GLOBAL_WPS = {}


def memax_estimate(kind, ffpar, lep, mxlo, mxhi, per_mx=True):
    """Bound of |M|^2 for the accept-reject.  per_mx=True: a bound tabulated on a 60-point m_X grid
    (max over 20000 phase-space points per node, x 1.3, the larger of the two neighbouring nodes), so that
    the accept-reject at fixed m_X never exhausts; per_mx=False: one global bound (for B_rate)."""
    if ffpar is None:
        return lambda mx: np.ones_like(mx)
    grid = np.linspace(mxlo, mxhi, 60)
    mxv = []
    for m in grid:
        k = 20000
        mm = np.full(k, min(m, MB - ML[lep] - 1e-4))
        p4, w, wm = genbod(np.full(k, MB), [np.full(k, ML[lep]), np.zeros(k), mm])
        q2 = mass2(p4[:, 0] + p4[:, 1])
        cth = cos_theta_l(p4[:, 0], p4[:, 1], p4[:, 2])
        mxv.append(np.max(me2(kind, np.clip(q2, 1e-9, None), mm, cth, ffpar)))
    mxv = 1.3 * np.array(mxv)
    if not per_mx:
        g = float(mxv.max())
        return lambda mx: np.full_like(mx, g)
    up = np.maximum(np.maximum(mxv[:-1], mxv[1:]), 1e-300)

    def f(mx):
        i = np.clip(np.searchsorted(grid, mx) - 1, 0, len(up) - 1)
        return up[i]
    return f


def decay_X(pX, mX, final):
    """X at given four-momenta (B frame) -> final state; returns D four-vector (the D+-) and M_X check."""
    n = len(mX)
    bX = pX[:, 1:] / pX[:, 0:1]
    if final in ('D_eta', 'Dst_eta'):
        mD = MDP if final == 'D_eta' else MDST
        a, b = two_body(mX, mD, META)
        pD = a
    else:
        mD = MDP if final == 'D_pipi' else MDST
        p4 = flat_ps(mX, [mD, MPI, MPI], n)
        pD = p4[:, 0]
    pD = boost(pD[:, None, :], bX)[:, 0]
    if final.startswith('Dst'):
        pD = dstar_to_d(pD)
    return pD


def dstar_to_d(pDst):
    n = len(pDst)
    a, b = two_body(np.full(n, MDST), MDP, MPI0)
    return boost(a[:, None, :], pDst[:, 1:] / pDst[:, 0:1])[:, 0]


def to_y4s(*vecs):
    n = len(vecs[0])
    EB = np.sqrt(MB ** 2 + PB_Y4S ** 2)
    b = rand_dirs(n) * (PB_Y4S / EB)
    return [boost(v[:, None, :], b)[:, 0] for v in vecs]


def lab_ok(pl, lep):
    """Recon_scripts/2_Reconstruction.py lines 62-63: e p > 0.3, mu p > 0.6 (lab); polar angle 17-150 deg (CDC)."""
    n = len(pl)
    lab = to_lab(pl)
    p = np.linalg.norm(lab[:, 1:], axis=1)
    th = np.degrees(np.arccos(lab[:, 3] / p))
    return (p > (0.3 if lep == 'e' else 0.6)) & (th > 17) & (th < 150)


def run_model_A(final, lep, n):
    mD = MDST if final.startswith('Dst') else MDP
    if final.endswith('eta'):
        p4 = flat_ps(MB, [ML[lep], 0.0, mD, META], n)
        pX = p4[:, 2] + p4[:, 3]
    else:
        p4 = flat_ps(MB, [ML[lep], 0.0, mD, MPI, MPI], n)
        pX = p4[:, 2] + p4[:, 3] + p4[:, 4]
    pD = p4[:, 2]
    if final.startswith('Dst'):
        pD = dstar_to_d(pD)
    pl, pnu = p4[:, 0], p4[:, 1]
    return finish(pl, pnu, pX, pD, lep), {}


def run_model_B(final, res, lep, n, variant):
    pdl = 'luna' if variant == 'B_luna' else 'rel08'
    m0, g, dm = PDL[pdl][res]
    mD = MDST if final.startswith('Dst') else MDP
    thr = mD + (META if final.endswith('eta') else 2 * MPI)
    hi = min(m0 + 15 * g, MB - ML[lep])
    ffpar = {'B_ev': (0.68, -0.2, 0.3), 'B_luna': (0.68, -0.2, 0.3), 'B_rate': (0.68, -0.2, 0.3),
             'B_blr': (0.70, 0.2, 0.6), 'B_ps3': None}[variant]
    reroll = variant == 'B_rate'
    lo = max(thr, m0 - dm)
    memax = memax_estimate(res, ffpar, lep, lo, hi, per_mx=not reroll)
    if reroll:
        GLOBAL_WPS[lep] = _wps_bound(lep, lo)
    sampler = lambda k: cauchy_mx(k, m0, g, dm, thr, hi)
    p4, mX, info = gen_semilep(n, lep, sampler, res, ffpar, reroll, memax)
    pl, pnu, pX = p4[:, 0], p4[:, 1], p4[:, 2]
    pD = decay_X(pX, mX, final)
    return finish(pl, pnu, pX, pD, lep), info


def _wps_bound(lep, mxlo):
    # GENBOD bound of the 3-body (l, nu, X) weight at the smallest m_X
    ml = ML[lep]
    return float(pcm(np.array([MB - mxlo]), ml, 0.0)[0] * pcm(np.array([MB]), ml + 0.0, mxlo)[0])


MK = 0.493677  # evt_rel08.pdl K+


def to_lab(p):
    n = len(p)
    return boost(p[:, None, :], np.tile([0, 0, BG_LAB / np.sqrt(1 + BG_LAB ** 2)], (n, 1)))[:, 0]


def d_ok(pDY):
    """D+ -> K- pi+ pi+ (flat phase space, a proxy for the Dalitz plot), lab cuts of
    Recon_scripts/2_Reconstruction.py lines 58-60: K p > 0.3, pi p > 0.1, thetaInCDCAcceptance (17-150 deg)."""
    n = len(pDY)
    d = flat_ps(MDP, [MK, MPI, MPI], n)
    ok = np.ones(n, bool)
    bD = pDY[:, 1:] / pDY[:, 0:1]
    for i, pmin in enumerate((0.3, 0.1, 0.1)):
        lab = to_lab(boost(d[:, i][:, None, :], bD)[:, 0])
        p = np.linalg.norm(lab[:, 1:], axis=1)
        th = np.degrees(np.arccos(lab[:, 3] / p))
        ok &= (p > pmin) & (th > 17) & (th < 150)
    return ok


def finish(pl, pnu, pX, pD, lep):
    q2 = mass2(pl + pnu)
    mX = np.sqrt(np.clip(mass2(pX), 0, None))
    plY, pDY = to_y4s(pl, pD)
    return dict(pl=np.linalg.norm(plY[:, 1:], axis=1), pD=np.linalg.norm(pDY[:, 1:], axis=1),
                mX=mX, q2=q2, lab=lab_ok(plY, lep), accD=d_ok(pDY))


def summ(x):
    return dict(mean=float(np.mean(x)), q16=float(np.quantile(x, 0.16)), q50=float(np.quantile(x, 0.5)),
                q84=float(np.quantile(x, 0.84)))


def mode_of(x, lo, hi, bw=0.02):
    h, e = np.histogram(x, bins=np.arange(lo, hi + bw, bw))
    i = np.argmax(h)
    return float(0.5 * (e[i] + e[i + 1]))



OUT = 'Samples/dec/bbbar_gap_shape_maps.json'
BIN = 0.1           # GeV, before merging
MIN_EVENTS = 1000   # merge bins until each has at least this many phase-space (model A) events


def ratio_map(xa, xb, xmax):
    """Ratio of unit-normalized densities f_B / f_A on 0.1 GeV bins, merged from both ends until each bin
    has MIN_EVENTS model-A events; the first and last bins are open (0 and +inf)."""
    edges = list(np.arange(0.0, xmax + BIN, BIN))
    while True:
        ha = np.histogram(xa, bins=edges + [np.inf])[0]
        small = np.flatnonzero(ha < MIN_EVENTS)
        if not len(small):
            break
        # merge the outermost small bin with its inner neighbour
        if small[-1] > len(ha) // 2:
            del edges[small[-1]]          # upper half: merge with the bin below
        else:
            del edges[small[0] + 1]       # lower half: merge with the bin above
    full = edges + [np.inf]
    fa = np.histogram(xa, bins=full)[0] / len(xa)
    fb = np.histogram(xb, bins=full)[0] / len(xb)
    w = fb / fa
    return dict(edges=[float(e) for e in edges[1:]], ratio=[float(x) for x in w],
                f_phsp=[float(x) for x in fa], n_phsp=int(len(xa)), n_res=int(len(xb)))


if __name__ == '__main__':
    import datetime
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    cases = [('D_eta', ['D0s']), ('Dst_eta', ['D1p']), ('D_pipi', ['D0s', 'D1p']), ('Dst_pipi', ['D0s', 'D1p'])]
    maps = {}
    for lep in ('e', 'mu'):
        for final, reslist in cases:
            a, _ = run_model_A(final, lep, n)
            bs = [run_model_B(final, res, lep, n // len(reslist), 'B_ev')[0] for res in reslist]
            b = {k: np.concatenate([x[k] for x in bs]) for k in ('pl', 'pD')}
            key = f'{final}|{lep}'
            maps[key] = dict(pl=ratio_map(a['pl'], b['pl'], 2.6), pD=ratio_map(a['pD'], b['pD'], 2.6),
                             mean_pl=[float(a['pl'].mean()), float(b['pl'].mean())],
                             mean_pD=[float(a['pD'].mean()), float(b['pD'].mean())])
            print(key, 'mean p*_l %.3f -> %.3f, p*_D %.3f -> %.3f' % (*maps[key]['mean_pl'], *maps[key]['mean_pD']),
                  flush=True)
    out = dict(created=datetime.date.today().isoformat(), n_per_sample=n,
               source='scripts/mc_truth/gap_shape_toy.py (toy: release-08 phase space vs EvtGen-like resonant '
                      'gap model); keys "<D|Dst>_<eta|pipi>|<e|mu>"; "edges" are the inner bin edges in GeV '
                      '(first bin from 0, last to infinity); "ratio" = f_resonant / f_phase-space per bin',
               maps=maps)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', OUT)
