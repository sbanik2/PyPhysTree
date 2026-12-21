"""Nelder-Mead refinement of the parameters selected by fit.py.

Refines params_best.txt on data_train.xyz, reports errors on the training,
validation and test sets, and saves final_params.txt and final.tersoff.
"""
import time

import numpy as np
from scipy.optimize import minimize

from fit import CFG, LB, UB, errors, load, write_tersoff


def main():
    scfg = CFG["simplex"]
    w_e, w_f = float(scfg["energy_weight"]), float(scfg["force_weight"])
    x0 = np.loadtxt(CFG["files"]["params_best"])
    train = load(CFG["files"]["train"])

    delta = np.abs(x0) * float(scfg["variation_percent"]) / 100.0
    lb, ub = np.maximum(x0 - delta, LB), np.minimum(x0 + delta, UB)
    every = int(CFG["output"]["print_every"])
    best = {"score": np.inf, "mae_e": np.nan, "mae_f": np.nan, "eval": 0}
    count = [0]
    t0 = time.time()
    dump = open(CFG["files"]["dump_simplex"], "w")
    dump.write("# parameters | objective | MSE_E x1000 | MSE_F x1000 | MAE_E (meV/atom) | MAE_F (meV/A)\n")

    def objective(x):
        count[0] += 1
        n = count[0]
        if np.any(x < lb) or np.any(x > ub):
            score, mse_e, mse_f, mae_e, mae_f = 1e9, np.nan, np.nan, np.nan, np.nan
        else:
            mse_e, mse_f, mae_e, mae_f = errors(x, train)
            score = w_e * mse_e + w_f * mse_f
            if score < best["score"]:
                best.update(score=score, mae_e=1000 * mae_e, mae_f=1000 * mae_f, eval=n)
        dump.write(",".join(map(str, x)) + f" | {score} | {mse_e * 1000} | {mse_f * 1000}"
                   f" | {1000 * mae_e:.4f} | {1000 * mae_f:.4f}\n")
        if n % every == 0:
            dump.flush()
            print(f"eval {n:>7} | best objective {best['score']:.6g} (eval {best['eval']}) | "
                  f"MAE_E {best['mae_e']:8.2f} meV/atom | MAE_F {best['mae_f']:8.2f} meV/A | "
                  f"{time.time() - t0:7.0f} s", flush=True)
        return score

    print(f"Simplex on {len(train['natoms'])} training structures, max {scfg['max_evals']} evaluations")
    res = minimize(objective, x0, method="Nelder-Mead", options={"maxfev": int(scfg["max_evals"])})
    dump.close()

    np.savetxt(CFG["files"]["params_final"], res.x)
    write_tersoff(res.x, CFG["files"]["tersoff_final"])

    print(f"\n{'set':<12}{'structures':>11}{'E MAE':>10}{'E RMSE':>10}{'F MAE':>10}{'F RMSE':>10}")
    print(f"{'':<12}{'':>11}{'(meV/atom)':>20}{'(meV/A)':>20}")
    for name in ("train", "validation", "test"):
        data = train if name == "train" else load(CFG["files"][name])
        mse_e, mse_f, mae_e, mae_f = errors(res.x, data)
        print(f"{name:<12}{len(data['natoms']):>11}{1000 * mae_e:>10.2f}{1000 * np.sqrt(mse_e):>10.2f}"
              f"{1000 * mae_f:>10.2f}{1000 * np.sqrt(mse_f):>10.2f}")
    print(f"\nSaved {CFG['files']['params_final']} and {CFG['files']['tersoff_final']}")


if __name__ == "__main__":
    main()
