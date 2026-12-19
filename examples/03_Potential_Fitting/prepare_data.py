"""Deterministically split train.xyz into fitting and validation subsets; test.xyz is not modified."""
from pathlib import Path
import numpy as np
from ase.io import read, write
import phys_utils as phys

cfg = phys.CFG
source = Path(cfg['files']['train_source'])
train = Path(cfg['files']['train'])
validation = Path(cfg['files']['validation'])
fraction = float(cfg['split']['validation_fraction'])
seed = int(cfg['split']['seed'])
if not (0 < fraction < 1):
    raise ValueError('validation_fraction must lie between 0 and 1')
if train.exists() or validation.exists():
    raise SystemExit('Split outputs already exist. Refusing to overwrite; remove them explicitly to regenerate.')
atoms = read(str(source), index=':')
if len(atoms) < 2:
    raise ValueError('Need at least two structures for a training/validation split')
rng = np.random.default_rng(seed)
indices = rng.permutation(len(atoms))
n_val = max(1, min(len(atoms)-1, int(round(len(atoms)*fraction))))
val_ids = set(map(int, indices[:n_val]))
train_atoms = [a for i,a in enumerate(atoms) if i not in val_ids]
val_atoms = [a for i,a in enumerate(atoms) if i in val_ids]
# extxyz preserves the reference energy/forces for ASE's single-point calculator.
write(str(train), train_atoms, format='extxyz')
write(str(validation), val_atoms, format='extxyz')
# Verify exported references remain readable before proceeding with fitting.
for path, expected in [(train,len(train_atoms)), (validation,len(val_atoms))]:
    recovered = read(str(path),index=':')
    if len(recovered) != expected:
        raise RuntimeError(f'{path}: expected {expected} structures, found {len(recovered)}')
    for a in recovered:
        a.get_potential_energy()
        a.get_forces()
print(f'Wrote {len(train_atoms)} training and {len(val_atoms)} validation structures (seed={seed}).')
print('test.xyz is unchanged and must not be used for selection or fitting.')
