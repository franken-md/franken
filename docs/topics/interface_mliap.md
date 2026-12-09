# LAMMPS ML-IAP

| **Software** | **Backbones** | **Usage** |
| --- | --- | --- |
| LAMMPS | MACE | CLI: [`franken.wrap_mace_lammps`](../reference/franken-cli/franken.create_lammps_model.rst) with the `--mliap` option |

Similar to the deprecated [MACE LAMMPS](interface_mace_lammps.md) interface, [LAMMPS ML-IAP](https://developer.nvidia.com/blog/enabling-scalable-ai-driven-molecular-dynamics-simulations/) is an add-on to LAMMPS to support multi-GPU MD simulations.
The prerequisite to using this interface is a LAMMPS installation with the ML-IAP option enabled (the compilation flags required are detailed in the installation section below).
The interface is **currently only available for MACE models**. 

The basic steps required to run a Franken model with this interface are:
 1. Compile the model using `franken/calculators/mace_inf_wrap.py`:
    ```bash
    franken.wrap_mace_lammps --model_path=<best_ckpt.pt> --mliap
    ```
    The compiled model will be saved in the same directory as the original model, with `-mliap_lammps` appended to the filename.
 2. Configure the ML-IAP pair style like this. More details available in the [documentation](https://docs.lammps.org/pair_mliap.html).
    ```
    pair_style mliap unified <best_ckpt-mliap_lammps.pt> 0
    ```
 3. Run LAMMPS. 

 ## Installation

LAMMPS should be installed with the following options (enabled e.g. via cmake):
 - `PKG_ML-IAP=ON`
 - `MLIAP_ENABLE_PYTHON=ON`
 - `PKG_ML-SNAP=ON`
 - `PKG_KOKKOS=ON`
 - `PKG_PYTHON=ON`
 - `BUILD_SHARED_LIBS=ON`
 - `BUILD_MPI=ON`
other add-ons are optional (e.g. the EXTRA-FIX package).
A guide on intalling LAMMPS with ML-IAP is avaialble [here](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html), which includes making the `lammps.mliap` package available from Python (necessary to wrap the Franken model).

An additional poorly documented requirement is a valid `cupy` installation. In most cases binaries can be obtained with pip directly (e.g. `pip install cupy-cuda12x`), but see the [documentation](https://docs.cupy.dev/en/stable/install.html) for more details.


## Sample LAMMPS Configuration

LAMMPS should be configured as normal, using the `pair_style mliap` pair computer. As an example, the LAMMPS input file we use for testing the interface (on a water-molecule dataset) is as follows

```
#package kokkos newton on neigh half
units           metal
atom_style      atomic
boundary        p p p
newton          on
atom_modify     map yes

read_data       water.lammpsdata
mass            1 1   # H
mass            2 16  # O

pair_style      mliap unified best_ckpt-mliap_lammps.pt 0
pair_coeff      * * H O
timestep        0.001

thermo          1
thermo_style    custom step temp pe ke etotal
thermo_modify   flush yes

velocity        all create 300 1 dist gaussian
fix             integrate all nve
fix             thermostat all langevin 300 300 0.01 1

run             1000
```

A basic command for running LAMMPS ML-IAP in single-GPU model is
```bash
lmp -k on g 1 --sf kk -i lammps.in -l lammps.log
```
