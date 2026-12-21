import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from fit import CFG, _batch, load

FONT = "Helvetica.ttf"
if not os.path.exists(FONT):
    FONT = "Other_Potentials_performance_check/Helvetica.ttf"
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
    mpl.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
mpl.rcParams["font.size"] = 16
plt.rc("axes", unicode_minus=False)

SETS = [("train", "Train"), ("validation", "Validation"), ("test", "Test")]

x = np.loadtxt(CFG["files"]["params_final"])


def predict(stack):
    rows = np.arange(len(stack["natoms"]), dtype=np.int64)
    e, f = _batch(stack["pos"], stack["natoms"], stack["cell"], stack["pbc"], rows, x, 1, True)
    nat = stack["natoms"]
    mask = np.arange(f.shape[1])[None, :] < nat[:, None]
    return stack["e_ref"], e / nat, stack["f_ref"][mask].ravel(), f[mask].ravel()


def parity(ax, true, pred, color, unit):
    mae = np.mean(np.abs(true - pred)) * 1000
    ax.scatter(true, pred, alpha=0.5, s=60, edgecolor="k", linewidth=0.2, c=color)
    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "k--")
    ax.text(0.05, 0.95, f"{round(mae, 2)} {unit}", transform=ax.transAxes,
            fontsize=15, verticalalignment="top")
    return mae


fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for j, (key, label) in enumerate(SETS):
    e_true, e_pred, f_true, f_pred = predict(load(CFG["files"][key]))
    mae_e = parity(axes[0, j], e_true, e_pred, "#17B139", "meV/atom")
    mae_f = parity(axes[1, j], f_true, f_pred, "#FCA728", r"meV/$\AA$")
    axes[0, j].set_title(label, size=18)
    axes[0, j].set_xlabel("E$_{DFT}$ (eV/atom)", size=18)
    axes[1, j].set_xlabel(r"F$_{DFT}$ (eV/$\AA$)", size=18)
    print(f"{label:<11} E MAE {mae_e:8.2f} meV/atom   F MAE {mae_f:8.2f} meV/A")

axes[0, 0].set_ylabel("E$_{Tersoff}$ (eV/atom)", size=18)
axes[1, 0].set_ylabel(r"F$_{Tersoff}$ (eV/$\AA$)", size=18)

plt.tight_layout()
plt.savefig("parity_all.png", dpi=300, bbox_inches="tight")
