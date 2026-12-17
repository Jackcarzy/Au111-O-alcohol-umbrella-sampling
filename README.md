# Umbrella sampling inputs: alcohols on O*-covered Au(111) at 16 μC·cm⁻²

Input files for the umbrella sampling simulations of ethanol (EtOH), 1-butanol (BuOH), and 1-hexanol (HxOH) on an O*-covered Au(111) surface (1.00 ML) with a surface charge density of 16 μC·cm⁻².

## Layout

```
EtOH_ML_1.00/   (ligand PA2)
BuOH_ML_1.00/   (ligand PA4)
HxOH_ML_1.00/   (ligand PA6)
  └── dist_XX.XX/          umbrella window, hydroxyl O z-position restrained at XX.XX Å
        ├── run_MC.py      simulation driver (OpenMM + PLUMED restraint, 50 ns production)
        ├── MC.py          MM system setup (surface charge, neutralization, etc.)
        ├── OPLS_LJ.py     OPLS Lennard-Jones combining rules
        ├── ffdir/         PDB structure, force-field and residue XML files
        └── others/        job script, SLURM submission script, atom mapping, source ligand XML
```

Each system has 14 windows from 13.00 Å to 19.50 Å in 0.50 Å steps. The restraint is harmonic on `O_OH.z` with κ = 20.0 (PLUMED units, length in Å).

## Requirements

- OpenMM
- PLUMED with the `openmm-plumed` plugin
- NumPy

## Running a window

```bash
cd EtOH_ML_1.00/dist_18.50
python -u run_MC.py > sim.out
```

Outputs are written to `output_files/` and the collective variables to `COLVAR`.
