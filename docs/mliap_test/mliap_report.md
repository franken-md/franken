I tested the `mliap` branch with multi-GPU LAMMPS on Leonardo. **Multi-GPU works, but only after fixing three bugs in the branch.** With the fixes in place:

- energies, forces and pressure from LAMMPS match `FrankenCalculator`;
- results are identical on 1, 2, 4 and 8 GPUs (8 GPUs = 2 nodes);
- strong scaling is good: 84% efficiency at 8 GPUs.

The details are below.

**Attachments:**
- `franken_mliap_fixes.patch`: all fixes, plus a new regression test and a one-line docs fix. It applies cleanly with `git apply` on `161312d`.
- The scripts and inputs I used: `prepare_system.py`, `in.check`, `in.md`, `run_mgpu.sh`, `compare.py`, `diag_forces.py`.

---

## TL;DR

| # | Where | Bug | Symptom |
|---|---|---|---|
| 1 | `franken/calculators/__init__.py` | Commit `02783d9` re-added eager imports of the optional wrappers (metatomic, torch-sim). This undoes `a776357` ("remove optional dependencies from calc init"). | `franken.wrap_mace_lammps` fails with `ModuleNotFoundError: No module named 'metatrain'` unless the metatomic extra is installed. So does any import of `franken.calculators.*`, including `FrankenCalculator`. |
| 2 | `LAMMPSMLIAPInferenceWrapper.compute_forces` | `data.elems` is used as atomic numbers, but LAMMPS passes **0-based indices into `element_types`**. | Wrong species: with `mace-mh-0` (Z = 1…89), H becomes "Z = 0" and O becomes Z = 7 (N). Water frame: **+5.08 eV instead of −942.95 eV**. No error is raised. |
| 3 | `LAMMPSMLIAPInferenceWrapper._update_lammps_data` | Franken's `EDGE_FORCES` are **−dE/dr_ij**, but `update_pair_forces_gpu` expects **+dE/dr_ij**. | All forces in LAMMPS are exactly inverted (correlation −1 with ASE). NVE MD blows up to ~1.9·10⁵ K within 50 steps. |

The current tests miss bugs 2 and 3:
- `test_mliap_interface` passes atomic numbers in `elems`, and only checks that `data.energy` is a `float`.
- The `test/md` dataset is a single 2-atom Cu cell whose forces are ~0 by symmetry, so even a value check would not catch the sign.

The patch adds a test that catches both bugs (section 5).

---

## 1. Setup

- **Machine:** Leonardo Booster, 4× A100-SXM-64GB per node, driver 535.274.02 (CUDA 12.2).
- **Modules:** `gcc/12.2.0`, `cuda/12.6`, `openmpi/4.1.6--gcc--12.2.0-cuda-12.2`, `cmake/3.27.9`.
- **Python environment:** Python 3.12, torch 2.14.1+cu126, `cupy-cuda12x` 14.2.0, `mace-torch` from pip, franken `mliap` @ `161312d` installed with `pip install -e ".[mace]"`. No cuEquivariance.
- **LAMMPS:** `develop` ("13 Nov 2026"), Kokkos 5.2.1, double precision. Built with `kokkos-cuda.cmake` plus:
  ```
  -D Kokkos_ARCH_AMPERE80=ON -D BUILD_MPI=ON -D BUILD_SHARED_LIBS=ON -D PKG_KOKKOS=ON
  -D PKG_ML-IAP=ON -D PKG_ML-SNAP=ON -D MLIAP_ENABLE_PYTHON=ON -D PKG_PYTHON=ON
  -D Python_EXECUTABLE=$(which python)
  ```
  followed by `make install-python`.
- **Model:** franken, Gaussian random features (4096, length scale 20, L2 1e-8, force weight 100) on `mace_mh/0` (`interaction_block: 2`, 89 elements, r_max = 6 Å, float32). Trained on 100 frames of a water dataset. Validation MAE: 0.60 meV/atom (energy), 12.8 meV/Å (forces).
- **Export:** `franken.wrap_mace_lammps --model_path best_ckpt.pt --backbone_path_or_id mace-mh-0.model --mliap`. I passed the backbone explicitly because compute nodes have no internet.
- **Run command:**
  ```
  mpirun -np N lmp -k on g <gpus/node> -sf kk -pk kokkos newton on neigh half -in ...
  ```
  with `pair_style mliap unified best_ckpt-mliap_lammps.pt 0`, `pair_coeff * * H O`, `atom_modify map yes`, `newton on`.
- **Reference:** `FrankenCalculator` on the same frame: 192 atoms, cubic cell of ~12.9 Å, off-diagonal cell components (~2·10⁻⁵ Å) zeroed so the LAMMPS and ASE frames coincide.

## 2. Bug 1: eager optional imports in `franken/calculators/__init__.py`

`02783d9` ("Add ML-IAP documentation") changed the file to:

```python
from .ase_calc import FrankenCalculator
from .mace_inf_wrap import MaceInferenceWrapper, LAMMPSMLIAPInferenceWrapper
from .metatomic_inf_wrap import MetatomicInferenceWrapper   # needs metatrain
from .torchsim_inf_wrap import FrankenTorchSimModel
```

The console script `franken.wrap_mace_lammps` points to `franken.calculators.mace_inf_wrap:wrap_mace_cli`. Importing it runs the package `__init__`, which fails without `metatrain`:

```
File ".../franken/calculators/metatomic_inf_wrap.py", line 6, in <module>
    from metatrain.utils.sum_over_atoms import sum_over_atoms
ModuleNotFoundError: No module named 'metatrain'
```

`mace_inf_wrap` itself imports `mace` through the backbone wrapper, which is also an optional extra. The patch therefore restores the `a776357` behaviour: only `FrankenCalculator` is imported eagerly, and a short docstring says to import the other wrappers from their modules.

I checked the impact with `grep`. Nothing in `franken/`, `tests/` or `docs/` imports these names from the package; everything uses the submodules. `torch.load` of an exported model also resolves the class through `franken.calculators.mace_inf_wrap`, so existing exports keep working.

## 3. Bug 2: `data.elems` holds element indices, not atomic numbers

### Symptom

Same frame:

| | Energy |
|---|---|
| ASE | −942.948432 eV |
| LAMMPS (`run 0`) | **+5.084 eV** |
| DFT | −942.935 eV |

### Cause

In ML-IAP, `data.elems[i]` is the index of atom i's element in the model's `element_types`. It is set by `pair_coeff * * H O`. The wrapper builds `element_types = [chemical_symbols[s] for s in model.gnn.atomic_numbers]`. For `mace-mh-0` that list is Z = 1…89, so:

| Element | Index LAMMPS passes | What franken assumes |
|---|---|---|
| H | 0 | "Z = 0", no element: one-hot all zeros |
| O | 7 | Z = 7, i.e. nitrogen |

In `compute_forces` the wrapper does `species = torch.as_tensor(data.elems)` and passes it as `Configuration.atomic_numbers`. As a result:
- `atom_numbers_to_node_attrs` builds wrong one-hots;
- the per-Z feature scaler skips every atom (no `z_keys` match);
- `AtomicEnergiesShift` adds nothing (hence +5 eV instead of −943 eV).

There is no error, because the "value not in `all_nums`" check in `atom_numbers_to_node_attrs` is commented out for ghosts.

**Same convention in MACE's own wrapper** (`mace/calculators/lammps_mliap_mace.py`, mace-torch 0.3.16). It uses the indices directly as one-hot indices:

```python
species = torch.as_tensor(data.elems, dtype=torch.int64)
...
"node_attrs": torch.nn.functional.one_hot(species.to(self.device), num_classes=self.num_species)
```

### Fix

In `compute_forces`, map indices back to Z:

```python
# LAMMPS passes 0-based indices into `element_types` (i.e. into
# model.gnn.atomic_numbers), not atomic numbers: map them back to Z.
elem_idx = torch.as_tensor(data.elems, dtype=torch.int64)
z_table = self.model.gnn.atomic_numbers.to(elem_idx.device)
species = z_table[elem_idx]
```

I build `z_table` from `self.model.gnn.atomic_numbers` at call time, without a new attribute. This way models exported before the fix also work: they are pickled with `torch.save`, so the class code comes from the installed franken. A buffer registered in `__init__` would be tidier, but already-exported files would then have to be re-exported.

**Ghost atoms.** After this fix the results match ASE exactly with ~1935 ghosts per rank, and also across 2–8 GPUs. So `data.elems` evidently has valid indices for ghost atoms too. Two follow-ups seem worth considering:
- The comment in `_prepare_batch` ("The species for ghost atoms are set to 0") looks outdated.
- The commented-out check in `atom_numbers_to_node_attrs` could perhaps be re-enabled, because ghosts now match as well. That would turn this whole class of bug into a hard error. I have not tried it.

## 4. Bug 3: sign of the pair forces

### Symptom

After fixing bug 2, the energy was right but the forces were exactly inverted. Output of `diag_forces.py`, 192 atoms:

```
F_lmp - F_ase            max|d| = 6.5828  MAE = 1.43188 eV/A
F_lmp + F_ase            max|d| = 0.0000  MAE = 0.00001 eV/A
best fit F_lmp ~ s*F_ase: s = -1.0000, correlation = -1.0000
F_ase - F_dft            MAE = 0.00638 eV/A    (ASE is right)
```

NVE MD, 0.5 fs, starting at 300 K: 185 910 K after 50 steps, with 191 "dangerous builds" in 192 steps.

### Cause

Franken defines `EDGE_FORCES_KEY` as the negative gradient. `franken/rf/model.py`, in `_predict_efs`:

```python
edge_forces = -torch.stack(grad_lst, 0).view(n_sols, -1, 3).detach()   # = -dE/d(edge_vectors)
```

`_update_lammps_data` passes this unchanged to `data.update_pair_forces_gpu`. MACE negates explicitly before handing the edge forces to LAMMPS (`mace/modules/utils.py`, `get_outputs`):

```python
edge_forces = compute_forces(energy=energy, positions=vectors, ...)   # -dE/dvectors
if edge_forces is not None:
    edge_forces = -1 * edge_forces  # Match LAMMPS sign convention
```

So ML-IAP expects **+dE/dr_ij**.

### Fix

```python
def _update_lammps_data(self, data, atom_energies, pair_forces, natoms):
    # franken's EDGE_FORCES are -dE/dr_ij, while LAMMPS ML-IAP
    # (update_pair_forces_gpu) expects +dE/dr_ij: flip the sign.
    pair_forces = (-pair_forces).contiguous().double()
    ...
```

**Virial check.** LAMMPS computes the virial from the same pair forces, so this also checks that pressure is right. After the fix, `run 0` matches `FrankenCalculator` stress:

| Pressure (bar) | LAMMPS | ASE |
|---|---|---|
| Total | −1747.94 | −1747.89 |
| Pxx / Pyy / Pzz | −900.30 / −3158.34 / −1185.18 | −900.2 / −3158.3 / −1185.2 |

## 5. New regression test (included in the patch)

`tests/test_mace_inf_wrap.py::test_mliap_matches_franken_potential` builds:

- **a system where both bugs matter:** a small model on `mace_mp/small` with random RF weights and non-zero atomic energies, run on three rattled fcc CuNi supercells (32 atoms, two species, forces of order 1 eV/Å);
- **a stand-in for the LAMMPS data object** (`_FakeMLIAPData`) that follows the ML-IAP conventions:
  - `elems` = indices into `element_types`;
  - `rij` points from `pair_i` to the periodic image of `pair_j`, as in LAMMPS;
  - `forward_exchange` / `reverse_exchange` are the identity, since there are no ghosts;
  - `update_pair_forces_gpu(fij)` assembles atom forces by the chain rule for `fij = +dE/drij`, adding `fij` to `F[pair_i]` and subtracting it from `F[pair_j]`.

The test then compares `data.energy` and the assembled forces with `FrankenPotential.load(...)(["energy", "forces"], config)`.

I ran it on CPU against each state of the code:

| Code | Result |
|---|---|
| `161312d` | collection error, `No module named 'metatrain'` (bug 1) |
| + `__init__` fix only | **fails** on energy: expected −132.06, got −106.58 (bug 2) |
| + `__init__` + species fix | **fails** on forces: 96/96 elements, greatest relative difference **2.000015** (bug 3) |
| all fixes | passes; the whole `test_mace_inf_wrap.py -k cpu` gives 4 passed, 3 skipped (PET) |

The stand-in is self-consistent by construction (chain rule), so it cannot prove what real LAMMPS does. Real LAMMPS is covered by the end-to-end checks below.

## 6. End-to-end validation on Leonardo (with all fixes)

### Single GPU, 192 water atoms, vs `FrankenCalculator`

| | LAMMPS | ASE |
|---|---|---|
| Energy | −942.9484448 eV | −942.9484326 eV (dE = 1.2·10⁻⁵ eV) |
| Forces | max\|F_lmp − F_ase\| = 3.8·10⁻⁵ eV/Å | |
| Pressure | see section 4 | |

The residual differences come from the float32 backbone. NVE, 200 steps of 0.5 fs: T ≈ 330–350 K; `TotEng` drops 0.013 eV in the first 50 steps, then stays flat.

### Multi-GPU, the same frame replicated 3×3×3 (5184 atoms), vs 1 GPU

Ghost features are exchanged between the 2 interaction layers, within a node and across nodes.

| GPUs | dPE (eV) | max\|dF\| (eV/Å) | Pressure (bar) |
|---|---|---|---|
| 1 | — (PE = −25459.6080960) | — | −1747.9414 |
| 2 | 2.6·10⁻⁵ | 4.8·10⁻⁶ | −1747.9359 |
| 4 | 5.0·10⁻⁵ | 5.5·10⁻⁶ | −1747.9349 |
| 8 (2 nodes) | 3.9·10⁻⁵ | 4.5·10⁻⁶ | −1747.9360 |

- **Consistency with the single frame:** PE(5184) = 27 × PE(192) to all printed digits, and the pressure is unchanged.
- **NVE, 500 steps:** T, PE and TotEng agree to 5–6 significant digits across 1/2/4/8 GPUs for the whole run. `TotEng` drops ~0.28 eV in the first 50 steps (5·10⁻⁵ eV/atom, the same as at 192 atoms and the same for every GPU count), then stays within −25258.88 … −25259.00 eV with no drift.

### Performance (strong scaling, 5184 atoms)

| GPUs | steps/s | katom-step/s | speed-up | efficiency |
|---|---|---|---|---|
| 1 | 1.72 | 8.9 | 1.00× | 100% |
| 2 | 3.39 | 17.6 | 1.98× | 99% |
| 4 | 6.38 | 33.1 | 3.72× | 93% |
| 8 (2 nodes) | 11.53 | 59.8 | 6.72× | 84% |

With 192 atoms on 1 GPU: 23.7 steps/s, i.e. 4.6 katom-step/s. `Pair` takes ≥ 97% of the loop time, so absolute speed is set by the model: `mace-mh-0` in float32, 4096 RFs, no cuEquivariance. Communication is not the bottleneck. I have not yet tried larger systems (weak scaling, memory limit per GPU).

## 7. Smaller notes and documentation suggestions (`docs/topics/interface_mliap.md`)

1. **Line 19** says `pair_style mliap unified <best_ckpt-lammps.pt> 0`, but the exported file is `<best_ckpt-mliap_lammps.pt>`, as on line 16 and in the sample input. This is fixed in the patch.
2. **The run example uses `--sf kk`.** I used `-sf kk` and did not check whether `--sf` is accepted. Adding `-pk kokkos newton on neigh half` and a multi-GPU example could help:
   ```
   mpirun -np 4 lmp -k on g 4 -sf kk -pk kokkos newton on neigh half -in in.lammps
   ```
3. **Build notes that would have saved me time:**
   - The current `cmake/presets/kokkos-cuda.cmake` no longer sets a GPU architecture. Kokkos auto-detects it, which cannot work on GPU-less login nodes, so `-D Kokkos_ARCH_<ARCH>=ON` is needed (`AMPERE80` for A100).
   - With `BUILD_SHARED_LIBS=ON`, linking `lmp` fails on a node without the NVIDIA driver (`libcuda.so.1 ... not found`, undefined `cuCtxPushCurrent_v2`). Finish `make` on a GPU node, or link with `-Wl,--allow-shlib-undefined`.
   - Use `pip install cupy-cuda12x`: the `[cuda]` extra pulls the source package `cupy`. Cython is needed for `MLIAP_ENABLE_PYTHON`.
   - On clusters without internet on compute nodes, export with `--backbone_path_or_id <local file>`.
   - On Leonardo, OpenMPI 4.1.6 has no Slurm PMI support. `lmp` must be started with `mpirun`, even for 1 rank; `srun` or a bare `lmp` inside an allocation aborts in `MPI_Init`.
4. **The `--rf_weight_id` help text** says "Head of the model to be converted to LAMMPS". Something like "ID of the RF weights (for checkpoints with multiple solutions)" would be clearer.
5. **cuEquivariance:** I did not install it, since the wrapper has a TODO for the conversion.
6. **Precision:** the ML-IAP wrapper keeps the backbone dtype (float32 for `mace-mh-0`), while Kokkos runs in double. Agreement is ~1e-5 eV, which is fine. It might be worth documenting, or offering a `--dtype` option.

## 8. Reproducing

All scripts are in my public folder in Leonardo here: `/leonardo/pub/userexternal/mvezzell/mliap_test`, while the exported model are here: `/leonardo/pub/userexternal/mvezzell/models`. Ask me if you can't reach the folders.

```bash
python prepare_system.py --xyz val_from_split.xyz --index 0 --model best_ckpt.pt --backbone mace-mh-0.model
#   -> system.data, ref_ase.txt (E, P), forces_ase.dat
mpirun -np 1 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.check \
       -var MODEL best_ckpt-mliap_lammps.pt -var NX 1 -var NY 1 -var NZ 1 -var TAG 1gpu_111 -log log.check.1gpu_111
python compare.py                                    # E/P/F vs ASE and across GPU counts
python diag_forces.py forces_1gpu_111.dump --dft val_from_split.xyz
sbatch -N 2 run_mgpu.sh                              # 8 GPUs; see the header for 1/2/4
```

To check the patch and the new test:

```bash
git apply --check franken_mliap_fixes.patch && git apply franken_mliap_fixes.patch
pytest tests/test_mace_inf_wrap.py -k "mliap" -q
```
