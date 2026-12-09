# Multi-GPU MD with franken + LAMMPS ML-IAP on Leonardo, using shared installations

This guide shows how to run multi-GPU molecular dynamics on the Leonardo Booster with a **franken model** through LAMMPS ML-IAP. You use a ready-made installation instead of building your own. Everything lives in a colleague's public folder:

```
SHARED=/leonardo/pub/userexternal/mvezzell
```

```
Scripts are here: /leonardo/pub/userexternal/mvezzell/mliap_test
Models are here: /leonardo/pub/userexternal/mvezzell/models
```

| What | Path |
|---|---|
| Conda environment (torch, franken, mace, cupy, LAMMPS Python module) | `$SHARED/miniconda3/envs/franken-mliap` |
| franken source (branch `mliap` + fixes) | `$SHARED/franken` |
| LAMMPS executable (Kokkos/CUDA for A100, ML-IAP, Python) | `$SHARED/lammps/build-mliap/lmp` |
| Environment script (modules + conda + `$LMP`) | `$SHARED/mliap_test/env_mliap.sh` |
| Example inputs, job script and check scripts | `$SHARED/mliap_test` |

**Already tested and validated** with a water model:
- runs on 1, 2, 4 and 8 GPUs (8 GPUs = 2 nodes);
- energies, forces and pressure match franken's ASE calculator;
- 84% parallel efficiency on 8 GPUs with ~5000 atoms.

## Read this first

- **Read-only.** You cannot install anything into this environment, and you don't need to. If you need extra Python packages, build your own environment .
- **It is a live installation.** When I update franken or the environment, your next runs use the updated version so maybe something will not work.
- **Only franken models with a MACE backbone** are supported by franken's ML-IAP interface.
- **Compute nodes have no internet.** Downloads (for example a backbone checkpoint) must happen on the login node.
- **Billing:** jobs run on *your* project account (`-A <YOUR_ACCOUNT>`).

## 1. Environment script

Load the shared environment script, in every interactive session and in every job:

```bash
source /leonardo/pub/userexternal/mvezzell/mliap_test/env_mliap.sh
```

It loads the modules (gcc, CUDA, CUDA-aware OpenMPI), activates the conda environment and sets `$LMP` to the LAMMPS executable. It uses absolute paths, so it works from any account. Do not use `$PUBLIC` to reach it: for you, `$PUBLIC` points to your own folder.

To customise it (for example extra modules), copy it to your home and source your copy instead.

Quick check on the login node:

```bash
source /leonardo/pub/userexternal/mvezzell/mliap_test/env_mliap.sh
python -c "import franken, mace, lammps; print('ok')"
$LMP -h | grep -A 15 "Installed packages"     # should list KOKKOS ML-IAP ML-SNAP PYTHON
```

`$LMP -h` may complain about `libcuda.so.1` on the login node. That is normal: the NVIDIA driver only exists on GPU nodes.

## 2. Export your franken model for LAMMPS

### 2.1 Backbone checkpoint

The exporter needs the MACE backbone checkpoint your model was trained on. Compute nodes are offline, so have a local copy first:
- copy it from wherever you trained (franken caches backbones in `~/.franken/gnn_checkpoints/mace/`); or
- download it on the login node. The URLs are in `$SHARED/franken/franken/backbones/registry.json`:
  ```bash
  grep -A2 '"mace_mh/0"' $SHARED/franken/franken/backbones/registry.json   # replace with your backbone ID
  wget -P ~/backbones <remote URL printed above>
  ```

### 2.2 Export

Run it in an interactive session on a GPU node:

```bash
srun -A <YOUR_ACCOUNT> -p boost_usr_prod --qos=boost_qos_dbg -N1 --ntasks=1 \
     --cpus-per-task=8 --gres=gpu:1 --time=00:30:00 --pty bash
source /leonardo/pub/userexternal/mvezzell/mliap_test/env_mliap.sh

franken.wrap_mace_lammps --model_path /path/to/best_ckpt.pt \
    --backbone_path_or_id /path/to/backbone.model --mliap
# -> writes /path/to/best_ckpt-mliap_lammps.pt next to your checkpoint
```

These warnings are harmless:
- `torch.jit` deprecation warnings;
- `cuequivariance ... not available`;
- `torch-sim import failed`;
- `The backbone path/id changed ...`.

## 3. LAMMPS input

The essential lines (see `$SHARED/mliap_test/in.md` for a complete example):

```lammps
units           metal
atom_style      atomic
boundary        p p p
newton          on
atom_modify     map yes

read_data       system.data          # atom types 1, 2, ... as in pair_coeff below
mass            1 1.008              # if not in the data file
mass            2 15.999

pair_style      mliap unified /path/to/best_ckpt-mliap_lammps.pt 0
pair_coeff      * * H O              # element of type 1, type 2, ... (must be elements of the model)

timestep        0.0005               # ps
velocity        all create 300.0 12345 mom yes rot yes dist gaussian
fix             1 all nve            # or nvt / npt
thermo          50
run             1000
```

To convert an ASE structure into a data file:

```python
from ase.io import read, write
a = read("structure.xyz")
write("system.data", a, format="lammps-data", specorder=["H", "O"], atom_style="atomic")
```

`specorder` must match the order of elements in `pair_coeff`.

## 4. Job script (1 MPI rank per GPU)

Save as `run_lmp.sh`:

```bash
#!/bin/bash
#SBATCH -A <YOUR_ACCOUNT>
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg          # debug QOS: <= 30 min, <= 2 nodes; remove for production
#SBATCH -N 1                          # nodes
#SBATCH --ntasks-per-node=4           # = GPUs per node (max 4)
#SBATCH --gres=gpu:4                  # = GPUs per node
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH -o lmp_%j.out

source /leonardo/pub/userexternal/mvezzell/mliap_test/env_mliap.sh
export OMP_NUM_THREADS=1
GPN=$SLURM_NTASKS_PER_NODE

# On Leonardo, start LAMMPS with mpirun (srun / bare lmp abort in MPI_Init)
mpirun -np $SLURM_NTASKS --map-by ppr:${GPN}:node:PE=8 --bind-to core \
    $LMP -k on g $GPN -sf kk -pk kokkos newton on neigh half \
    -in in.lammps -log log.lammps
```

How to launch it:

| GPUs | Command |
|---|---|
| 1 | `sbatch --ntasks-per-node=1 --gres=gpu:1 run_lmp.sh` |
| 4 (1 node) | `sbatch run_lmp.sh` |
| 8 (2 nodes) | `sbatch -N 2 run_lmp.sh` |

`g` is the number of GPUs **per node**, so it stays 4 with 2 nodes.

A complete, tested example is `$SHARED/mliap_test/run_mgpu.sh`. It runs a step-0 check plus a short NVE on 1–8 GPUs and takes the model via `--export=ALL,MODEL=...`. Copy it to your folder together with its inputs, and set `-A` to your account.

## 5. Check that your model behaves (strongly recommended)

Before production, compare one configuration between LAMMPS and franken's ASE calculator:

1. Run a `run 0` with `thermo_style custom step pe press` and `thermo_modify format float %20.12g`.
2. Compute the reference:
   ```python
   from ase.io import read
   from franken.rf.model import FrankenPotential
   from franken.calculators.ase_calc import FrankenCalculator
   a = read("structure.xyz")
   m = FrankenPotential.load("best_ckpt.pt", map_location="cuda",
                             backbone_path_or_id="/path/to/backbone.model")
   a.calc = FrankenCalculator(m, device="cuda")
   print(a.get_potential_energy())
   ```
3. The two energies should agree to about 1e-5 eV (the MACE backbones are float32).

For forces and pressure, `$SHARED/mliap_test` has ready-made scripts: `prepare_system.py` (reference energy, forces and pressure), `in.check`, `compare.py` and `diag_forces.py`. Copy them to your own folder and use them from there.

Also run a short NVE: `etotal` must stay flat. If the temperature explodes within a few dozen steps, something is wrong.

## 6. Performance hints

- **Measured** with a water model (`mace-mh-0` backbone + 4096 random features), 5184 atoms: ~9 katom-step/s per A100. With 8 GPUs the efficiency is 84%.
- **System size:** small systems underuse the GPU. Aim for several thousand atoms per GPU or more.
- **Debug QOS:** `boost_qos_dbg` is limited to 30 minutes and 2 nodes. For longer runs use the normal QOS: remove that line.

## 7. Troubleshooting

| Message | Fix |
|---|---|
| `OMPI was not built with SLURM's PMI support` / abort in `MPI_Init` | Start `lmp` with `mpirun`, not `srun` or bare `lmp` |
| `Permission denied` on `$SHARED/...` | I should have given permission |
| `ModuleNotFoundError` for franken, torch or lammps inside LAMMPS | `env_mliap.sh` was not sourced in the job |
| `No module named 'metatrain'` at export | Old bug currently fixed in my installation |
| Download error during export | Use `--backbone_path_or_id` with a local file (section 2.1) |
| Crash or hang only with more than one GPU | Add `gpu/aware off` after `-pk kokkos newton on neigh half` |
| `CUDA out of memory` | Too many atoms per GPU: use more GPUs |
