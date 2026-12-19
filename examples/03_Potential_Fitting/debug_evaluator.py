"""Diagnose potential-fitting failures before launching an MCTS search.

Run in examples/03_Potential_Fitting/: python debug_evaluator.py
Uses settings.yaml and phys_utils.py without modifying them.
"""
import traceback
from pathlib import Path
import numpy as np
from ase.io import read
import phys_utils as phys

# Candidate visible in the user's failing optimization run.
FAILED_RUN_CANDIDATE = np.array([
    1.7988131330942576, 1.9645018538958476, 831745.2036526344,
    309.33193291563794, -0.3355823803783993, 2.236177178451194,
    0.47581983486661406, 1.6992808830605628, 165.9878038113663,
    5.251286883889207, 1.0205578874890633, 2.208410522082877,
    996.61550004832
], dtype=float)

def main():
    train_file = Path(phys.CFG['files']['train'])
    print('Training file:', train_file.resolve(), 'exists:', train_file.exists(), flush=True)
    if not train_file.exists():
        raise SystemExit('Missing train_fit.xyz: run python prepare_data.py first')
    structures = read(str(train_file), index=':5')
    print('Loaded structures:', len(structures), flush=True)
    refs = []
    for idx, atoms in enumerate(structures):
        try:
            ref_energy = atoms.get_potential_energy() / len(atoms)
            ref_forces = atoms.get_forces().copy()
        except Exception:
            print('Reference dataset cannot provide energy or forces for structure', idx, flush=True)
            traceback.print_exc()
            raise SystemExit(1)
        refs.append((ref_energy, ref_forces))
        print(f'Structure {idx}: atoms={len(atoms)}, reference E/atom={ref_energy:.6g}', flush=True)
    midpoint = (phys.LB + phys.UB)/2
    candidates = [('failed-run candidate', FAILED_RUN_CANDIDATE), ('bounds midpoint', midpoint)]
    for name, x in candidates:
        print('\nCandidate:', name, flush=True)
        print('All components within bounds:', bool(np.all((x >= phys.LB) & (x <= phys.UB))), flush=True)
        print('Parameters:', x, flush=True)
        # Match the production evaluator: one calculator per candidate, reused across structures.
        calc = phys.get_calculator(x)
        for idx, (atoms, (ref_energy, ref_forces)) in enumerate(zip(structures, refs)):
            trial = atoms.copy()  # preserve reference atoms
            try:
                trial.calc = calc
                pred_energy = trial.get_potential_energy()/len(trial)
                pred_forces = trial.get_forces()
                e2 = (pred_energy - ref_energy)**2
                f2 = np.mean((pred_forces-ref_forces)**2)
                score = 10*(1000*e2+f2)
                print('LAMMPS SUCCESS', f'structure={idx}', 'energy MSE:', e2, 'force MSE:', f2, 'objective:', score, flush=True)
            except Exception as exc:
                print('LAMMPS FAILED:', f'structure={idx}', repr(exc), flush=True)
                traceback.print_exc()
                break
    print('\nThis diagnostic tests the first five structures per candidate, not the entire training set.', flush=True)

if __name__ == '__main__':
    main()
