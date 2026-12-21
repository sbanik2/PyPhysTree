"""Tersoff potential fitting for Al nanoclusters with MCTS.

Searches the 13 Tersoff parameters on data_train.xyz, re-evaluates the best
candidates on data_validation.xyz and saves the selected parameters to
params_best.txt. Settings are read from settings.yaml.

Parameter order: gamma, lambda3, c, d, h, n, beta, lambda2, B, R, D, lambda1, A
(LAMMPS pair_style tersoff, m = 1). Energies and forces are computed with a
Numba implementation of the LAMMPS Tersoff form; LAMMPS is not required.
"""
import logging
import math
import random
import time
import warnings

import numpy as np
import yaml
from numba import njit, prange

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

with open("settings.yaml") as fh:
    CFG = yaml.safe_load(fh)

LB = np.array(CFG["bounds"]["lb"], dtype=float)
UB = np.array(CFG["bounds"]["ub"], dtype=float)


# -------------------- Tersoff energies and forces --------------------

_HALF_PI = 0.5 * math.pi
_QUARTER_PI = 0.25 * math.pi
_EXP_CLIP = 69.0776


@njit(cache=True)
def _fc(r, R, D):
    if r < R - D:
        return 1.0
    if r > R + D:
        return 0.0
    return 0.5 * (1.0 - math.sin(_HALF_PI * (r - R) / D))


@njit(cache=True)
def _fc_d(r, R, D):
    if r < R - D or r > R + D:
        return 0.0
    return -(_QUARTER_PI / D) * math.cos(_HALF_PI * (r - R) / D)


@njit(cache=True)
def _gijk(cos_t, gamma, c2, d2, h):
    u = h - cos_t
    return gamma * (1.0 + c2 / d2 - c2 / (d2 + u * u))


@njit(cache=True)
def _gijk_d(cos_t, gamma, c2, d2, h):
    u = h - cos_t
    den = d2 + u * u
    return -2.0 * gamma * c2 * u / (den * den)


@njit(cache=True)
def _ex(delr, lam3, m):
    arg = (lam3 * delr) ** 3 if m == 3 else lam3 * delr
    if arg > _EXP_CLIP:
        return 1.0e30
    if arg < -_EXP_CLIP:
        return 0.0
    return math.exp(arg)


@njit(cache=True)
def _ex_d(delr, lam3, m):
    arg = (lam3 * delr) ** 3 if m == 3 else lam3 * delr
    if arg > _EXP_CLIP:
        e = 1.0e30
    elif arg < -_EXP_CLIP:
        e = 0.0
    else:
        e = math.exp(arg)
    if m == 3:
        return 3.0 * lam3 ** 3 * delr * delr * e
    return lam3 * e


@njit(cache=True)
def _bij(zeta, beta, n, c1, c2, c3, c4):
    tmp = beta * zeta
    if tmp > c1:
        return 1.0 / math.sqrt(tmp)
    if tmp > c2:
        return (1.0 - tmp ** (-n) / (2.0 * n)) / math.sqrt(tmp)
    if tmp < c4:
        return 1.0
    if tmp < c3:
        return 1.0 - tmp ** n / (2.0 * n)
    return (1.0 + tmp ** n) ** (-1.0 / (2.0 * n))


@njit(cache=True)
def _bij_d(zeta, beta, n, c1, c2, c3, c4):
    tmp = beta * zeta
    if tmp > c1:
        return beta * -0.5 * tmp ** -1.5
    if tmp > c2:
        return beta * (-0.5 * tmp ** -1.5
                       * (1.0 - (1.0 + 1.0 / (2.0 * n)) * tmp ** (-n)))
    if tmp < c4:
        return 0.0
    if tmp < c3:
        return -0.5 * beta * tmp ** (n - 1.0)
    tmp_n = tmp ** n
    return -0.5 * (1.0 + tmp_n) ** (-1.0 - 1.0 / (2.0 * n)) * tmp_n / zeta


@njit(cache=True)
def _one_structure(pos, cell, pbc, p, m, want_forces):
    gamma, lam3, c, d, h, n, beta, lam2, B, R, D, lam1, A = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12])
    c2, d2 = c * c, d * d
    bc1 = (2.0 * n * 1.0e-16) ** (-1.0 / n)
    bc2 = (2.0 * n * 1.0e-8) ** (-1.0 / n)
    bc3, bc4 = 1.0 / bc2, 1.0 / bc1
    rc = R + D
    rc2 = rc * rc
    nat = pos.shape[0]

    # neighbor lists including every periodic image within the cutoff
    nimg = np.zeros(3, dtype=np.int64)
    if pbc[0] or pbc[1] or pbc[2]:
        vol = abs(np.linalg.det(cell))
        for a in range(3):
            if pbc[a]:
                cr = np.cross(cell[(a + 1) % 3], cell[(a + 2) % 3])
                height = vol / math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
                nimg[a] = int(math.ceil(rc / height))
    cap = nat * (2 * nimg[0] + 1) * (2 * nimg[1] + 1) * (2 * nimg[2] + 1)
    nb_idx = np.empty((nat, cap), dtype=np.int64)
    nb_vec = np.empty((nat, cap, 3))
    nb_r = np.empty((nat, cap))
    nb_n = np.zeros(nat, dtype=np.int64)
    for i in range(nat):
        for j in range(nat):
            for sx in range(-nimg[0], nimg[0] + 1):
                for sy in range(-nimg[1], nimg[1] + 1):
                    for sz in range(-nimg[2], nimg[2] + 1):
                        if j == i and sx == 0 and sy == 0 and sz == 0:
                            continue
                        dx = pos[j, 0] - pos[i, 0] + sx * cell[0, 0] + sy * cell[1, 0] + sz * cell[2, 0]
                        dy = pos[j, 1] - pos[i, 1] + sx * cell[0, 1] + sy * cell[1, 1] + sz * cell[2, 1]
                        dz = pos[j, 2] - pos[i, 2] + sx * cell[0, 2] + sy * cell[1, 2] + sz * cell[2, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < rc2:
                            k = nb_n[i]
                            nb_idx[i, k] = j
                            nb_vec[i, k, 0] = dx
                            nb_vec[i, k, 1] = dy
                            nb_vec[i, k, 2] = dz
                            nb_r[i, k] = math.sqrt(r2)
                            nb_n[i] = k + 1

    energy = 0.0
    grad = np.zeros((nat, 3))
    maxn = 0
    for i in range(nat):
        if nb_n[i] > maxn:
            maxn = nb_n[i]
    ux = np.empty(maxn)
    uy = np.empty(maxn)
    uz = np.empty(maxn)
    fcv = np.empty(maxn)
    fcdv = np.empty(maxn)
    for i in range(nat):
        ni = nb_n[i]
        for q in range(ni):
            r = nb_r[i, q]
            ux[q] = nb_vec[i, q, 0] / r
            uy[q] = nb_vec[i, q, 1] / r
            uz[q] = nb_vec[i, q, 2] / r
            fcv[q] = _fc(r, R, D)
            fcdv[q] = _fc_d(r, R, D)
        for jj in range(ni):
            j = nb_idx[i, jj]
            rij = nb_r[i, jj]
            ex_, ey_, ez_ = ux[jj], uy[jj], uz[jj]
            fc_ij = fcv[jj]
            fr = A * math.exp(-lam1 * rij)
            fa = -B * math.exp(-lam2 * rij)

            zeta = 0.0
            for kk in range(ni):
                if kk == jj:
                    continue
                cos_t = ex_ * ux[kk] + ey_ * uy[kk] + ez_ * uz[kk]
                zeta += fcv[kk] * _gijk(cos_t, gamma, c2, d2, h) * _ex(rij - nb_r[i, kk], lam3, m)

            b = _bij(zeta, beta, n, bc1, bc2, bc3, bc4)
            energy += 0.5 * fc_ij * (fr + b * fa)

            if want_forces:
                fc_d = fcdv[jj]
                dpair = (0.5 * (fc_d * fr - fc_ij * lam1 * fr)
                         + 0.5 * b * (fc_d * fa - fc_ij * lam2 * fa))
                grad[j, 0] += dpair * ex_
                grad[j, 1] += dpair * ey_
                grad[j, 2] += dpair * ez_
                grad[i, 0] -= dpair * ex_
                grad[i, 1] -= dpair * ey_
                grad[i, 2] -= dpair * ez_

                pref = 0.5 * fc_ij * fa * _bij_d(zeta, beta, n, bc1, bc2, bc3, bc4)
                if pref != 0.0:
                    for kk in range(ni):
                        if kk == jj:
                            continue
                        k = nb_idx[i, kk]
                        rik = nb_r[i, kk]
                        kx, ky, kz = ux[kk], uy[kk], uz[kk]
                        cos_t = ex_ * kx + ey_ * ky + ez_ * kz
                        fc_ik = fcv[kk]
                        g = _gijk(cos_t, gamma, c2, d2, h)
                        ex = _ex(rij - rik, lam3, m)
                        exd = _ex_d(rij - rik, lam3, m)
                        a1 = pref * fc_ik * g * exd
                        a2 = pref * (fcdv[kk] * g * ex - fc_ik * g * exd)
                        a3 = pref * fc_ik * _gijk_d(cos_t, gamma, c2, d2, h) * ex
                        gjx = a1 * ex_ + a3 * (kx - cos_t * ex_) / rij
                        gjy = a1 * ey_ + a3 * (ky - cos_t * ey_) / rij
                        gjz = a1 * ez_ + a3 * (kz - cos_t * ez_) / rij
                        gkx = a2 * kx + a3 * (ex_ - cos_t * kx) / rik
                        gky = a2 * ky + a3 * (ey_ - cos_t * ky) / rik
                        gkz = a2 * kz + a3 * (ez_ - cos_t * kz) / rik
                        grad[j, 0] += gjx
                        grad[j, 1] += gjy
                        grad[j, 2] += gjz
                        grad[k, 0] += gkx
                        grad[k, 1] += gky
                        grad[k, 2] += gkz
                        grad[i, 0] -= gjx + gkx
                        grad[i, 1] -= gjy + gky
                        grad[i, 2] -= gjz + gkz
    return energy, -grad


@njit(parallel=True, cache=True)
def _batch(pos, natoms, cells, pbcs, idx, p, m, want_forces):
    ns = idx.shape[0]
    e = np.empty(ns)
    f = np.zeros((ns, pos.shape[1], 3))
    for t in prange(ns):
        s = idx[t]
        na = natoms[s]
        es, fs = _one_structure(pos[s, :na], cells[s], pbcs[s], p, m, want_forces)
        e[t] = es
        f[t, :na] = fs
    return e, f


def _heights(cell):
    vol = abs(np.linalg.det(cell))
    return np.array([vol / np.linalg.norm(np.cross(cell[(a + 1) % 3], cell[(a + 2) % 3])) for a in range(3)])


def unwrap(atoms, bond=3.5):
    """Positions of a cluster made whole across periodic boundaries.

    Atoms are joined through minimum-image neighbors closer than ``bond``.
    Raises ValueError if the cluster does not form one connected piece.
    """
    p = atoms.get_positions().copy()
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    if not pbc.any():
        return p
    cell = np.asarray(atoms.get_cell())
    inv = np.linalg.inv(cell)
    placed = np.zeros(len(p), dtype=bool)
    placed[0] = True
    stack = [0]
    while stack:
        i = stack.pop()
        f = (p - p[i]) @ inv
        f -= np.where(pbc, np.round(f), 0.0)
        d = f @ cell
        near = np.nonzero((np.linalg.norm(d, axis=1) < bond) & ~placed)[0]
        p[near] = p[i] + d[near]
        placed[near] = True
        stack.extend(near.tolist())
    if not placed.all():
        raise ValueError("cluster is not connected at the given bond length")
    return p


def build_stack(atoms_or_path, periodic=False, bond=3.5, min_vacuum_cell=10.0):
    """Read structures (XYZ path or list of ASE Atoms) into padded arrays."""
    if isinstance(atoms_or_path, (str, bytes)) or hasattr(atoms_or_path, "__fspath__"):
        from ase.io import read
        atoms_list = read(atoms_or_path, index=":")
    else:
        atoms_list = list(atoms_or_path)
    S = len(atoms_list)
    natoms = np.array([len(a) for a in atoms_list], dtype=np.int64)
    nmax = int(natoms.max())
    pos = np.zeros((S, nmax, 3))
    cell = np.zeros((S, 3, 3))
    pbc = np.zeros((S, 3), dtype=np.bool_)
    e_ref = np.full(S, np.nan)
    f_ref = np.full((S, nmax, 3), np.nan)
    for s, a in enumerate(atoms_list):
        n = natoms[s]
        flags = np.asarray(a.get_pbc(), dtype=bool)
        c = np.asarray(a.get_cell())
        isolated = (not periodic) and (not flags.any() or _heights(c)[flags].min() >= min_vacuum_cell)
        if isolated:
            pos[s, :n] = unwrap(a, bond)
        else:
            pos[s, :n] = a.get_positions()
            cell[s] = c
            pbc[s] = flags
        f_ref[s, n:] = 0.0
        if a.calc is not None:
            try:
                e_ref[s] = a.get_potential_energy() / n
                f_ref[s, :n] = a.get_forces()
            except Exception:
                pass
    return {"pos": pos, "natoms": natoms, "cell": cell, "pbc": pbc, "e_ref": e_ref, "f_ref": f_ref}




def load(path):
    """Read an extended XYZ file into a coordinate stack."""
    return build_stack(path, periodic=bool(CFG["periodic"]))


def errors(x, stack, idx=None):
    """Energy-per-atom and force-component errors: (mse_e, mse_f, mae_e, mae_f) in eV units."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    rows = np.arange(len(stack["natoms"]), dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    e, f = _batch(stack["pos"], stack["natoms"], stack["cell"], stack["pbc"], rows, x, 1, True)
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(f))):
        return 1e9, 1e9, 1e9, 1e9
    nat = stack["natoms"][rows]
    de = stack["e_ref"][rows] - e / nat
    mask = np.arange(f.shape[1])[None, :] < nat[:, None]
    df = stack["f_ref"][rows][mask] - f[mask]
    return float(np.mean(de ** 2)), float(np.mean(df ** 2)), float(np.mean(np.abs(de))), float(np.mean(np.abs(df)))


def write_tersoff(x, path):
    """Write the parameters as a LAMMPS Tersoff potential file."""
    el = CFG["element"]
    with open(path, "w") as fh:
        fh.write(f"{el} {el} {el} 1.0 " + " ".join(f"{v:.12g}" for v in x) + "\n")


# -------------------- MCTS search --------------------

def main():
    from lgtree.lgtree import run_optimisation_mcts

    mcfg, ocfg, scfg = CFG["mcts"], CFG["objective"], CFG["selection"]
    seed = int(mcfg["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    sub_rng = np.random.default_rng(seed + 1)

    train = load(CFG["files"]["train"])
    n_train = len(train["natoms"])
    n_sub = int(ocfg["subsample_n"])
    w_e, w_f, scale = float(ocfg["energy_weight"]), float(ocfg["force_weight"]), float(ocfg["scale"])

    nbins = int(ocfg["nbins"])
    edges = np.histogram_bin_edges(train["e_ref"], bins=nbins)
    bin_of = np.clip(np.digitize(train["e_ref"], edges[1:-1]), 0, nbins - 1)
    bins = [np.nonzero(bin_of == b)[0] for b in range(nbins) if np.any(bin_of == b)]

    def subsample():
        if n_sub <= 0 or n_sub >= n_train:
            return None
        picked = [sub_rng.choice(r, k, replace=False)
                  for r in bins if (k := min(len(r), int(round(len(r) / n_train * n_sub))))]
        picked = np.concatenate(picked) if picked else np.empty(0, dtype=np.int64)
        if len(picked) > n_sub:
            picked = sub_rng.choice(picked, n_sub, replace=False)
        elif len(picked) < n_sub:
            rest = np.setdiff1d(np.arange(n_train), picked)
            picked = np.concatenate([picked, sub_rng.choice(rest, n_sub - len(picked), replace=False)])
        return np.sort(picked)

    history = []
    every = int(CFG["output"]["print_every"])
    best = {"score": np.inf, "mae_e": np.nan, "mae_f": np.nan, "eval": 0}
    t0 = time.time()
    dump = open(CFG["files"]["dump"], "w")
    dump.write("# parameters | objective | MSE_E x1000 | MSE_F x1000 | MAE_E (meV/atom) | MAE_F (meV/A)\n")

    def objective(x):
        mse_e, mse_f, mae_e, mae_f = errors(x, train, subsample())
        score = (w_e * mse_e + w_f * mse_f) * scale
        history.append((score, np.array(x, dtype=float)))
        n = len(history)
        if score < best["score"]:
            best.update(score=score, mae_e=1000 * mae_e, mae_f=1000 * mae_f, eval=n)
        dump.write(",".join(map(str, x)) + f" | {score} | {mse_e * 1000} | {mse_f * 1000}"
                   f" | {1000 * mae_e:.4f} | {1000 * mae_f:.4f}\n")
        if n % every == 0:
            dump.flush()
            print(f"eval {n:>7} | best objective {best['score']:.6g} (eval {best['eval']}) | "
                  f"MAE_E {best['mae_e']:8.2f} meV/atom | MAE_F {best['mae_f']:8.2f} meV/A | "
                  f"{time.time() - t0:7.0f} s", flush=True)
        return list(x), score

    print(f"Training structures: {n_train}; per objective call: {n_train if n_sub <= 0 else min(n_sub, n_train)}")
    logging.basicConfig(filename="mcts.log", level=logging.INFO, filemode="w")
    run_optimisation_mcts(
        objfunc=objective, logger=logging.getLogger("MCTS"), lb=LB, ub=UB,
        n_total_evals=int(mcfg["eval_cutoff"]), ntrees=int(mcfg["ntrees"]), top_k=int(mcfg["top_k"]),
        a_min=float(mcfg["a_min"]), a_max=float(mcfg["a_max"]), b0=float(mcfg["b0"]),
        explore_constant_min=float(mcfg["explore_min"]), alpha=float(mcfg["alpha"]),
        aggressive_drop_factor=float(mcfg["drop_factor"]), target=float(mcfg["target"]),
        sampling_mode="logistic", logistic_kwargs=dict(CFG["logistic"]), verbose=bool(CFG["output"]["verbose"]),
    )
    dump.close()
    print(f"\nSearch finished: {len(history)} evaluations in {time.time() - t0:.0f} s")
    print(f"Best on training: objective {best['score']:.6g} | MAE_E {best['mae_e']:.2f} meV/atom | "
          f"MAE_F {best['mae_f']:.2f} meV/A (eval {best['eval']})")

    validation = load(CFG["files"]["validation"])
    history.sort(key=lambda h: h[0])
    pool, seen = [], set()
    for _, x in history:
        key = tuple(np.round(x, 10))
        if key not in seen:
            seen.add(key)
            pool.append(x)
        if len(pool) == int(scfg["pool_size"]):
            break
    print(f"\nSelecting from the best {len(pool)} candidates on {len(validation['natoms'])} validation structures")
    print(f"{'ID':<4}{'MAE_E (meV/atom)':>18}{'MAE_F (meV/A)':>16}{'score':>12}")
    best, best_score = None, np.inf
    for i, x in enumerate(pool):
        _, _, mae_e, mae_f = errors(x, validation)
        score = float(scfg["energy_weight"]) * 1000 * mae_e + float(scfg["force_weight"]) * 1000 * mae_f
        print(f"{i:<4}{1000 * mae_e:>18.3f}{1000 * mae_f:>16.3f}{score:>12.3f}")
        if score < best_score:
            best, best_score = x, score
    np.savetxt(CFG["files"]["params_best"], best)
    print(f"\nSaved {CFG['files']['params_best']} (validation score {best_score:.3f})")


if __name__ == "__main__":
    main()