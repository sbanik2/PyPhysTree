
import numpy as np
from scipy.optimize import minimize
from ase.io import read
import phys_utils as phys

CFG = phys.CFG
STRATEGY = CFG['simplex']['strategy']
DUMP_SIMPLEX = CFG['files']['dump_simplex']
MAX_EVALS = CFG['simplex']['max_evals']  # Controlled by YAML

# Select Parameter File for Initial Guess
if STRATEGY == "energy":
    PARAM_FILE = CFG['files']['params_energy']
elif STRATEGY == "force":
    PARAM_FILE = CFG['files']['params_force']
else:
    PARAM_FILE = CFG['files']['params_balanced']

TRAIN_FILE = CFG['files']['train']
VAR_PERCENT = CFG['simplex']['variation_percent']


if __name__ == "__main__":

    # Clear previous simplex dump
    open(DUMP_SIMPLEX, 'w').close()

    print(f"--- STEP 3: Simplex ({STRATEGY.upper()}) ---")
    print(f"Max Evaluations: {MAX_EVALS}")

    try:
        x0 = np.loadtxt(PARAM_FILE)
    except Exception as e:
        exit(f"Error loading {PARAM_FILE}: {e}")

    print("Loading Training Data...")
    train_atoms = read(TRAIN_FILE, index=":")

    # Pre-calc DFT references
    for atoms in train_atoms:
        atoms.info['energy_dft'] = (
            atoms.get_potential_energy() / len(atoms)
        )
        atoms.info['forces_dft'] = (
            atoms.get_forces().flatten()
        )

    # Setup Bounds
    # Signed parameters (e.g., h < 0) need ordered local bounds.
    delta = np.abs(x0) * (VAR_PERCENT / 100.0)

    lb_local = np.maximum(x0 - delta, phys.LB)
    ub_local = np.minimum(x0 + delta, phys.UB)

    if np.any(lb_local > ub_local):
        raise ValueError(
            "Initial parameters lie outside permitted physical bounds"
        )

    # Objective Function with Logging
    def simplex_obj(x):

        # Bounds Check
        if np.any(x < lb_local) or np.any(x > ub_local):
            return 1e9

        # Evaluate on the full training dataset
        mse_e, mse_f = phys.evaluate_on_atoms(x, train_atoms)

        # Original simplex weighting:
        # Energy weight = 1000
        # Force weight  = 1000
        total_score = mse_e * 1000 + mse_f * 1000

        # Log parameters, total score, energy MSE, force MSE
        with open(DUMP_SIMPLEX, "a") as f:
            f.write(
                ",".join(map(str, x))
                + f" | {total_score} | {mse_e*1000} | {mse_f*1000}\n"
            )

        return total_score

    print(f"Running Simplex (logging to {DUMP_SIMPLEX})...")

    # Run Nelder-Mead with maxfev control
    res = minimize(
        simplex_obj,
        x0,
        method="Nelder-Mead",
        options={
            "maxfev": MAX_EVALS,
            "disp": True
        }
    )

    print("\n========== Simplex Complete ==========")
    print(f"Total evaluations: {res.nfev}")
    print(f"Final weighted objective: {res.fun:.8f}")
    print(f"Converged: {res.success}")
    print(f"Message: {res.message}")

    # Report energy and force errors for the final parameters
    final_mse_e, final_mse_f = phys.evaluate_on_atoms(
        res.x, train_atoms
    )

    print(f"Final Energy MSE: {final_mse_e:.8f}")
    print(f"Final Force MSE:  {final_mse_f:.8f}")
    print(f"Final Energy RMSE: {np.sqrt(final_mse_e):.8f} eV/atom")
    print(f"Final Force RMSE:  {np.sqrt(final_mse_f):.8f} eV/Angstrom")

    # Save Final Parameters
    output_filename = f"final_params_{STRATEGY}.txt"
    np.savetxt(output_filename, res.x)

    print(f"Parameters saved to {output_filename}")
