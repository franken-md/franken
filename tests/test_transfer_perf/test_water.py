"""Transfer-learning benchmark on bulk water.

For every backbone in ``GNN_CKPTS`` a franken model is trained once, and then
benchmarked with several *MD modes* (stored in the ``compile`` column of the
results database):

- ``jit`` / ``compile`` / ``none``: ASE molecular dynamics with the (optionally
  compiled) torch model, followed by a batched torch-sim throughput test.
- ``lammps-mliap``: LAMMPS molecular dynamics through the ML-IAP (KOKKOS)
  interface. Only available for MACE backbones, and only if a LAMMPS binary is
  given (``--lammps-bin`` or the ``LAMMPS_BIN`` environment variable).

Results are appended to a pickled list of dicts. Each entry contains the
configuration keys plus ``results_*`` keys; configurations already present in
the database are skipped.
"""

import argparse
import dataclasses
import datetime
import json
import hashlib
import math
import os
import pathlib
import pickle
import re
import subprocess
import time
import traceback
import warnings
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import ase
import ase.build
import ase.data
import ase.io
import ase.md
import ase.md.velocitydistribution
import ase.units
import numpy as np
import torch
from git import Repo

import franken
from franken.autotune import autotune
from franken.backbones.utils import CacheDir
from franken.backbones.wrappers.common_patches import unpatch_e3nn
from franken.calculators.ase_calc import FrankenCalculator
from franken.config import (
    AutotuneConfig,
    BackboneConfig,
    DatasetConfig,
    HPSearchConfig,
    MultiscaleGaussianRFConfig,
    SolverConfig,
)
from franken.data.base import Configuration
from franken.datasets.registry import DATASET_REGISTRY
from franken.rf.model import FrankenPotential
from franken.utils.misc import is_cuda_out_of_memory


warnings.filterwarnings("ignore", message="`torch.jit.load` is deprecated.")
warnings.filterwarnings("ignore", message="`torch.jit.save` is deprecated.")
warnings.filterwarnings("ignore", message="`torch.jit.script` is deprecated.")
warnings.filterwarnings("ignore", message="`torch.jit.interface` is deprecated.")
warnings.filterwarnings("ignore", message="the 'non_conservative_forces' output name is deprecated")
warnings.filterwarnings("ignore", message="The TorchScript type system doesn't support instance-level annotations")



# =============================================================================
# Settings
# =============================================================================

MD_DATA_INFO = {
    "data_type": "water",
    "num_molecules": 100,
    # "cell_reps": 5,  # 5^3 * 2 = 250 atoms
}
MD_OPTIONS = {
    "num_steps": 1000,
    "seed": 1,
}
TRAIN_OPTIONS = {
    "n_train_samples": 128,
    "n_rf": 8192,
    "seed": 1,
    "dset": "water",
}
TS_OPTIONS = {
    "num_steps": 100,
    "warmup_steps": 10,
    "batch_sizes": [1, 2, 4, 16, 64, 128],
}
LAMMPS_OPTIONS = {
    "warmup_steps": 10,  # separate LAMMPS `run`, excluded from timings
    "thermo_every": 1,
}

# Langevin MD parameters, shared by the ASE and LAMMPS backends.
MD_TEMPERATURE_K = 300.0
MD_TIMESTEP_FS = 1.0
MD_FRICTION_PER_FS = 0.1

TORCH_MODES = ("jit", "compile", "none")
LAMMPS_MLIAP_MODE = "lammps-mliap"

GNN_CKPTS: list[dict[str, Any]] = [
    {"family": "mace", "path_or_id": "mace_mp/small", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_mp/medium-0b3", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_mpa/medium-0", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_omat/small-0", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_omat/medium-0", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_matpes/pbe-0", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_mh/0", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_mh/1", "interaction_block": 2},
    {"family": "mace", "path_or_id": "mace_off/medium24", "interaction_block": 2},
    {"family": "pet", "path_or_id": "PET_MAD/xs_1.5"},
    {"family": "pet", "path_or_id": "PET_MAD/s_1.5"},
    {"family": "pet", "path_or_id": "PET_OMat/xs_1.0"},
    {"family": "pet", "path_or_id": "PET_OMat/s_1.0"},
    {"family": "pet", "path_or_id": "PET_OMat/m_1.0"},
    {"family": "pet", "path_or_id": "PET_OMat/l_1.0"},
]


def logtime() -> str:
    return datetime.datetime.now().isoformat()


def log(msg: str) -> None:
    print(f"[{logtime()}] {msg}")


def add_prefix(d: Mapping, prefix: str | None) -> dict:
    if prefix is None:
        return dict(d)
    return {f"{prefix}_{k}": v for k, v in d.items()}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def failed_md_result(exc_text: str) -> dict[str, Any]:
    return {
        "md_exception": exc_text,
        "md_stable": False,
        "md_iterations": 0,
        "md_time_per_atom": 0,
    }


# =============================================================================
# Training
# =============================================================================


@dataclass
class TrainedModel:
    info: dict[str, Any]
    model: FrankenPotential | None
    ckpt_path: pathlib.Path | str


def train_eval_franken(
    gnn_config: BackboneConfig,
    dset: str,
    n_train_samples: int,
    n_rf: int,
    seed: int,
    verbose: bool,
) -> TrainedModel:
    train_path = DATASET_REGISTRY.get_path(dset, "train", base_path=CacheDir.get())
    val_path = DATASET_REGISTRY.get_path(dset, "val", base_path=CacheDir.get())

    dataset_cfg = DatasetConfig(
        train_path=str(train_path),
        max_train_samples=n_train_samples,
        val_path=str(val_path),
    )
    rf_config = MultiscaleGaussianRFConfig(
        num_random_features=n_rf,
        length_scale_low=8,
        length_scale_high=32,
        length_scale_num=4,
        rng_seed=seed,
    )
    solver_cfg = SolverConfig(
        l2_penalty=HPSearchConfig(start=-12, stop=-5, num=8, scale="log"),
        force_weight=HPSearchConfig(start=0.01, stop=0.99, num=5, scale="linear"),
    )
    autotune_cfg = AutotuneConfig(
        dataset=dataset_cfg,
        solver=solver_cfg,
        backbone=gnn_config,
        rfs=rf_config,
        metrics=["energy_MAE", "forces_MAE"],
        seed=seed,
        jac_chunk_size="auto",
        run_dir="./results",
        console_logging_level="DEBUG" if verbose else "WARN",
        eval_splits=["val"],  # TODO: eval_splits doesn't work!
    )

    run_path = autotune(autotune_cfg)
    assert run_path is not None

    with open(run_path / "best.json", "r") as fh:
        best_log = json.load(fh)
    ckpt_path = run_path / "best_ckpt.pt"
    info = {
        "l2_penalty": best_log["hyperparameters"]["solver"]["l2_penalty"],
        "forces_weight": best_log["hyperparameters"]["solver"]["forces_weight"],
        "forces_MAE": best_log["metrics"]["validation"]["forces_MAE"],
        "energy_MAE": best_log["metrics"]["validation"]["energy_MAE"],
        "train_time": best_log["timings"]["cov_coeffs"],
    }
    model = FrankenPotential.load(ckpt_path, map_location="cpu")
    return TrainedModel(info=info, model=model, ckpt_path=ckpt_path)


# =============================================================================
# MD starting configurations
# =============================================================================


def box_size_from_n_molecules(n_mol: int, volume_per_mol: float = 30.0) -> float:
    return (n_mol * volume_per_mol) ** (1 / 3)


def build_water_box(n_mol: int) -> ase.Atoms:
    h2o = ase.build.molecule("H2O")
    L = box_size_from_n_molecules(n_mol)
    atoms = ase.Atoms(cell=[L, L, L], pbc=True)
    for _ in range(n_mol):
        mol = h2o.copy()
        mol.translate(np.random.rand(3) * L)  # random position
        mol.rotate(np.random.rand() * 360, "x")  # random orientation
        mol.rotate(np.random.rand() * 360, "y")
        mol.rotate(np.random.rand() * 360, "z")
        atoms += mol
    return atoms


def get_md_data(data_type: Literal["water", "diamond"], **kwargs) -> ase.Atoms:
    if data_type == "diamond":
        num_primitive_reps = kwargs.pop("cell_reps", 3)
        primitive = ase.build.bulk(name="C", crystalstructure="diamond", a=3.567)
        atoms = ase.build.make_supercell(primitive, num_primitive_reps * np.eye(3))
    elif data_type == "water":
        num_molecules = kwargs.pop("num_molecules", 100)
        atoms = build_water_box(num_molecules)
    else:
        raise ValueError(data_type)
    for key in kwargs.keys():
        warnings.warn(f"Data kwarg {key} was not used.")
    return atoms


# =============================================================================
# Torch backends: ASE MD and torch-sim throughput
# =============================================================================


def compile_model(model: FrankenPotential, mode: str):
    if mode == "jit":
        try:
            unpatch_e3nn()
        except Exception:
            pass
        return torch.jit.script(model)
    if mode == "compile":
        torch.compiler.config.capture_scalar_outputs = True
        return torch.compile(model)
    if mode == "none":
        return model
    raise ValueError(f"Unknown compile mode '{mode}'")


def batched_throughput_torchsim(
    model: FrankenPotential,
    atoms: ase.Atoms,
    batch_sizes: Sequence[int],
    device,
    dtype,
    num_steps: int,
    warmup_steps: int,
) -> dict[str, Any]:
    """Throughput of the torch-sim batched model (``atoms`` replicated ``batch_size`` times)."""
    import torch_sim.state
    from franken.calculators.torchsim_inf_wrap import FrankenTorchSimModel

    if warmup_steps >= num_steps:
        raise ValueError("warmup steps invalid")

    cell = torch.zeros((3, 3), dtype=torch.float32, device=device)
    pbc = torch.tensor(atoms.get_pbc(), dtype=torch.bool, device=device)
    cell[pbc] = torch.tensor(atoms.get_cell()[atoms.get_pbc()], dtype=torch.float32, device=device)  # type: ignore
    one_cfg = Configuration(
        atom_pos=torch.tensor(atoms.get_positions(), dtype=torch.float32, device=device),
        atomic_numbers=torch.tensor(atoms.get_atomic_numbers(), device=device, dtype=torch.int32),
        natoms=torch.tensor(len(atoms), device=device, dtype=torch.int32),
        cell=cell,
        batch_ids=torch.zeros(atoms.get_positions().shape[0], dtype=torch.int32, device=device),
        pbc=pbc,
    )
    ts_info = {}
    for batch_size in batch_sizes:
        try:
            batch_cfg = Configuration.concatenate([deepcopy(one_cfg) for _ in range(batch_size)])
            assert batch_cfg.cell is not None and batch_cfg.pbc is not None
            batch_tsstate = torch_sim.state.SimState(
                positions=batch_cfg.atom_pos,
                masses=torch.ones_like(batch_cfg.atom_pos),
                cell=batch_cfg.cell,
                pbc=batch_cfg.pbc,
                atomic_numbers=batch_cfg.atomic_numbers,
                system_idx=batch_cfg.batch_ids,
            )
            ts_wrap = FrankenTorchSimModel(model, device=device, dtype=dtype)
            times = []
            torch.cuda.synchronize()
            for i in range(num_steps):
                t_s = time.time()
                _ = ts_wrap(batch_tsstate)
                torch.cuda.synchronize()
                t_e = time.time()
                if i > warmup_steps:
                    times.append(t_e - t_s)
            ts_info[f"ts_time_per_atom_{batch_size}"] = float(np.mean(times) / len(atoms) / batch_size)
        except Exception as e:
            log(f"TorchSim error at batch size {batch_size}:")
            ts_info[f"ts_time_per_atom_{batch_size}"] = np.nan
            if is_cuda_out_of_memory(e):
                ts_info[f"ts_exception_{batch_size}"] = "OOM"
                break
            else:
                ts_info[f"ts_exception_{batch_size}"] = traceback.format_exc()
                log(traceback.format_exc())
    return ts_info


def molecular_dynamics_ase(
    model: FrankenPotential,
    atoms: ase.Atoms,
    gnn_config: BackboneConfig,
    device,
    dtype,
    num_steps: int,
    seed: int,
) -> dict[str, Any]:
    num_atoms = len(atoms)
    atoms.calc = FrankenCalculator(franken_ckpt=model, device=device, dtype=dtype, gnn_config=gnn_config)
    rng = np.random.default_rng(seed=seed)
    ase.md.velocitydistribution.MaxwellBoltzmannDistribution(atoms, temperature_K=MD_TEMPERATURE_K)
    integrator = ase.md.Langevin(
        atoms,
        timestep=MD_TIMESTEP_FS * ase.units.fs,
        temperature_K=MD_TEMPERATURE_K,
        friction=MD_FRICTION_PER_FS / ase.units.fs,
        rng=rng,
    )
    times = []
    eval_every = 1
    stable = True
    i = 0
    try:
        for i in range(num_steps // eval_every):
            t_s = time.time()
            integrator.run(eval_every)
            t_e = time.time()
            if i > 3:  # warmup for time collection
                times.append(t_e - t_s)
            energy = atoms.get_total_energy()
            # print(f"{i=} Energy: {float(energy):.4f}")
            assert not np.any(np.isnan(energy))
    except AssertionError:
        print("Unstable MD!")
        stable = False
    return {
        "md_time_per_atom": float(np.mean(times) / eval_every / num_atoms),
        "md_stable": stable,
        "md_iterations": i,
    }


def benchmark_torch(
    trained: TrainedModel,
    mode: str,
    md_data: ase.Atoms,
    gnn_config: BackboneConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    name = gnn_config.path_or_id
    try:
        model = compile_model(trained.model, mode)
    except Exception:
        log(f"failed to compile {name} with mode '{mode}'")
        return {"compile_exception": traceback.format_exc()}

    log(f"Starting ASE MD for {name}")
    seed_everything(MD_OPTIONS["seed"])
    try:
        md_info = molecular_dynamics_ase(
            model, deepcopy(md_data), gnn_config=gnn_config, device=device, dtype=dtype, **MD_OPTIONS
        )
    except Exception:
        md_info = failed_md_result(traceback.format_exc())

    log(f"Starting TorchSim throughput test for {name}")
    ts_info = batched_throughput_torchsim(
        model=model, atoms=deepcopy(md_data), device=device, dtype=dtype, **TS_OPTIONS
    )
    return md_info | ts_info


# =============================================================================
# LAMMPS ML-IAP backend (MACE backbones only)
# =============================================================================

LAMMPS_INPUT_TEMPLATE = """\
# Generated by test_water.py
units           metal
atom_style      atomic
boundary        p p p
newton          on
atom_modify     map yes

read_data       "{data_file}"
{mass_lines}

pair_style      mliap unified "{model_file}" 0
pair_coeff      * * {elements}
timestep        {timestep_ps}

thermo          {thermo_every}
thermo_style    custom step temp pe ke etotal
thermo_modify   flush yes

velocity        all create {temperature} {seed} dist gaussian
fix             integrate all nve
fix             thermostat all langevin {temperature} {temperature} {damp_ps} {seed}

# Warmup (excluded from timings)
run             {warmup_steps}
# Production
run             {num_steps}
"""

_LOOP_TIME_RE = re.compile(
    r"Loop time of (?P<time>\S+) on \d+ procs for (?P<steps>\d+) steps with (?P<atoms>\d+) atoms"
)


@dataclass
class LammpsRunLog:
    """Thermo output and timing of a single LAMMPS ``run`` command."""

    thermo: list[dict[str, float]]
    loop_time: float | None = None  # None if the run did not complete
    num_steps: int | None = None
    num_atoms: int | None = None

    @property
    def completed(self) -> bool:
        return self.loop_time is not None

    @property
    def is_finite(self) -> bool:
        return all(math.isfinite(v) for row in self.thermo for v in row.values())

    @property
    def steps_done(self) -> int:
        if len(self.thermo) == 0:
            return 0
        return int(self.thermo[-1]["Step"] - self.thermo[0]["Step"])


def parse_lammps_log(text: str) -> list[LammpsRunLog]:
    """Split a LAMMPS log into one :class:`LammpsRunLog` per ``run`` command."""
    runs: list[LammpsRunLog] = []
    header: list[str] | None = None
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        tokens = line.split()
        if tokens[:1] == ["Step"]:  # thermo header
            header, rows = tokens, []
            continue
        if header is None:
            continue
        loop_match = _LOOP_TIME_RE.match(line)
        if loop_match is not None:
            runs.append(LammpsRunLog(
                thermo=rows,
                loop_time=float(loop_match["time"]),
                num_steps=int(loop_match["steps"]),
                num_atoms=int(loop_match["atoms"]),
            ))
            header = None
            continue
        if len(tokens) == len(header):
            try:
                rows.append(dict(zip(header, map(float, tokens))))
            except ValueError:
                pass  # e.g. a WARNING line with the same number of tokens
    if header is not None:  # LAMMPS died in the middle of a run
        runs.append(LammpsRunLog(thermo=rows))
    return runs


def export_mliap_model(ckpt_path: pathlib.Path) -> pathlib.Path:
    """Wrap a trained franken checkpoint for the LAMMPS ML-IAP interface."""
    from franken.calculators.mace_inf_wrap import init_wrapper

    return pathlib.Path(init_wrapper(str(ckpt_path), rf_weight_id=None, mliap=True))


def write_lammps_inputs(
    atoms: ase.Atoms,
    model_file: pathlib.Path,
    work_dir: pathlib.Path,
    num_steps: int,
    seed: int,
    warmup_steps: int,
    thermo_every: int,
) -> pathlib.Path:
    """Write the LAMMPS data and input files to ``work_dir``; returns the input file."""
    work_dir.mkdir(parents=True, exist_ok=True)
    # LAMMPS atom type i <-> elements[i - 1]
    elements = sorted(set(atoms.get_chemical_symbols()), key=lambda s: ase.data.atomic_numbers[s])

    data_file = work_dir / "system.lammpsdata"
    ase.io.write(data_file, atoms, format="lammps-data", specorder=elements, atom_style="atomic")

    mass_lines = "\n".join(
        f"mass            {i} {ase.data.atomic_masses[ase.data.atomic_numbers[el]]:.6f}  # {el}"
        for i, el in enumerate(elements, start=1)
    )
    in_file = work_dir / "in.lammps"
    in_file.write_text(LAMMPS_INPUT_TEMPLATE.format(
        data_file=data_file.resolve(),
        mass_lines=mass_lines,
        model_file=model_file.resolve(),
        elements=" ".join(elements),
        timestep_ps=MD_TIMESTEP_FS * 1e-3,
        thermo_every=thermo_every,
        temperature=MD_TEMPERATURE_K,
        seed=seed,
        damp_ps=1e-3 / MD_FRICTION_PER_FS,
        warmup_steps=warmup_steps,
        num_steps=num_steps,
    ))
    return in_file


def lammps_command(
    lammps_bin: str, in_file: pathlib.Path, log_file: pathlib.Path, device: torch.device
) -> list[str]:
    """Command line for a KOKKOS run of LAMMPS (the ML-IAP python coupling needs KOKKOS)."""
    if device.type == "cuda":
        kokkos = ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half"]
    else:
        kokkos = ["-k", "on", "-sf", "kk"]
    in_file = in_file.resolve()
    log_file = log_file.resolve()
    return [lammps_bin, *kokkos, "-in", str(in_file), "-l", str(log_file)]


def lammps_environment(device: torch.device) -> dict[str, str]:
    env = dict(os.environ)
    # LAMMPS unpickles the wrapped model, so franken must be importable from its cwd.
    franken_root = str(pathlib.Path(franken.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [franken_root, env.get("PYTHONPATH")]))
    if device.type == "cpu":
        env["MACE_ALLOW_CPU"] = "true"
    return env


def molecular_dynamics_lammps_mliap(
    model_file: pathlib.Path,
    atoms: ase.Atoms,
    lammps_bin: str,
    work_dir: pathlib.Path,
    device: torch.device,
    num_steps: int,
    seed: int,
    warmup_steps: int,
    thermo_every: int,
) -> dict[str, Any]:
    in_file = write_lammps_inputs(
        atoms, model_file, work_dir,
        num_steps=num_steps, seed=seed, warmup_steps=warmup_steps, thermo_every=thermo_every,
    )
    log_file = work_dir / "log.lammps"
    proc = subprocess.run(
        lammps_command(lammps_bin, in_file, log_file, device),
        cwd=work_dir,
        env=lammps_environment(device),
        capture_output=True,
        text=True,
    )
    (work_dir / "stdout.txt").write_text(proc.stdout)
    (work_dir / "stderr.txt").write_text(proc.stderr)

    # The outcome is judged from the log rather than the exit code: some LAMMPS
    # builds segfault while finalizing the embedded python interpreter, after
    # the simulation has completed successfully.
    runs = parse_lammps_log(log_file.read_text() if log_file.is_file() else "")
    production = runs[1] if len(runs) >= 2 else None
    completed = production is not None and production.completed
    stable = completed and all(r.is_finite for r in runs)
    if completed:
        assert production is not None and production.loop_time is not None
        assert production.num_steps is not None and production.num_atoms is not None
        time_per_atom = production.loop_time / production.num_steps / production.num_atoms
    else:
        time_per_atom = float("nan")

    result: dict[str, Any] = {
        "md_time_per_atom": time_per_atom,
        "md_stable": stable,
        "md_iterations": production.steps_done if production is not None else 0,
        "md_log_path": str(log_file.resolve()),
        "md_lammps_returncode": proc.returncode,
    }
    if not completed:
        result["md_exception"] = (
            f"LAMMPS exited with code {proc.returncode}\n"
            f"--- stdout (tail) ---\n{proc.stdout[-3000:]}\n"
            f"--- stderr (tail) ---\n{proc.stderr[-3000:]}"
        )
    return result


def benchmark_lammps_mliap(
    trained: TrainedModel,
    md_data: ase.Atoms,
    gnn_config: BackboneConfig,
    device: torch.device,
    lammps_bin: str,
) -> dict[str, Any]:
    name = gnn_config.path_or_id
    try:
        log(f"exporting {name} for LAMMPS ML-IAP")
        model_file = export_mliap_model(trained.ckpt_path)
    except Exception:
        log(f"failed to export {name} for LAMMPS ML-IAP")
        return {"compile_exception": traceback.format_exc()}

    log(f"starting LAMMPS ML-IAP MD for {name}")
    try:
        return molecular_dynamics_lammps_mliap(
            model_file,
            md_data,
            lammps_bin=lammps_bin,
            work_dir=trained.ckpt_path.parent / "lammps_mliap",
            device=device,
            **MD_OPTIONS,
            **LAMMPS_OPTIONS,
        )
    except Exception:
        return failed_md_result(traceback.format_exc())


# =============================================================================
# Results database
# =============================================================================


class ResultsDB:
    def __init__(self, path: str | os.PathLike):
        self.path = pathlib.Path(path)
        self.entries: list[dict[str, Any]] = []
        self.ckpts: dict[str, TrainedModel] = {}

    def contains(self, config: dict[str, Any]) -> bool:
        """Whether ``db`` has an entry whose non-result keys are exactly ``config``."""
        for db_entry in self.entries:
            db_config = {k: v for k, v in db_entry.items() if not k.startswith("results_")}
            if db_config == config:
                return True
        return False

    def set_checkpoint(self, gnn_info: dict[str, str | int], ckpt: TrainedModel):
        gnn_info_hash = self.hash_dict(gnn_info)
        trained_ckpt = dataclasses.replace(ckpt, model=None)
        self.ckpts[gnn_info_hash] = trained_ckpt
        self.save()

    def get_checkpoint(self, gnn_info: dict[str, str | int]) -> TrainedModel | None:
        gnn_info_hash = self.hash_dict(gnn_info)
        return self.ckpts.get(gnn_info_hash)
    
    def hash_dict(self, d: dict) -> int:
        return hashlib.md5(json.dumps(d).encode('utf-8')).digest().hex()

    def add(self, config: dict[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
        entry = copy(config) | add_prefix(results, "results")
        self.entries.append(entry)
        self.save()
        return entry

    def save(self):
        with open(self.path, "wb") as fh:
            pickle.dump(self, fh)
            fh.flush()

    @staticmethod
    def load(path: str | os.PathLike):
        path = pathlib.Path(path)
        if path.exists():
            with open(path, "rb") as fh:
                results_db = pickle.load(fh)
            results_db.path = pathlib.Path(path)
        else:
            results_db = ResultsDB(path)
        return results_db


# =============================================================================
# Driver
# =============================================================================


def md_modes_for(gnn_ckpt: Mapping[str, Any], lammps_bin: str | None) -> list[str]:
    modes: list[str] = list(TORCH_MODES)
    if lammps_bin is not None and gnn_ckpt["family"].lower() == "mace":
        modes.append(LAMMPS_MLIAP_MODE)
    return modes


def make_config_key(
    gnn_ckpt: Mapping[str, Any], mode: str, commit: str, device: torch.device, dtype: torch.dtype,
) -> dict[str, Any]:
    key = {
        "commit": commit,
        "device": device.type,
        "dtype": str(dtype),
        "compile": mode,
        **add_prefix(gnn_ckpt, "gnn"),
        **add_prefix(MD_DATA_INFO, "md_data"),
        **add_prefix(MD_OPTIONS, "md"),
        **add_prefix(TRAIN_OPTIONS, "train"),
    }
    if mode == LAMMPS_MLIAP_MODE:
        key |= add_prefix(LAMMPS_OPTIONS, "lammps")
    else:
        key |= add_prefix(TS_OPTIONS, "ts")
    return key


def run(
    db_path: str, 
    lammps_bin: str | None,
    save_on_error: bool,
    rerun_md: bool,
) -> None:
    verbose = False
    md_data = get_md_data(**MD_DATA_INFO)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.float32
    repo = Repo(pathlib.Path(__file__).parent.resolve(), search_parent_directories=True)
    commit = repo.git.rev_parse("HEAD")
    db = ResultsDB.load(db_path)
    log(f"Loaded DB from {db_path}")
    log(f"DB contains {len(db.entries)} entries and {len(db.ckpts)} trained checkpoints")

    for gnn_ckpt in GNN_CKPTS:
        gnn_config = BackboneConfig.from_ckpt(gnn_ckpt)
        name = gnn_config.path_or_id
        log(f"Starting running tests on GNN: {name}")

        trained: TrainedModel | None = None
        if (ckpt_info := db.get_checkpoint(gnn_ckpt)) is not None:
            model = FrankenPotential.load(ckpt_info.ckpt_path, map_location="cpu")
            trained = TrainedModel(info=ckpt_info.info, model=model, ckpt_path=ckpt_info.ckpt_path)

        for mode in md_modes_for(gnn_ckpt, lammps_bin):
            config = make_config_key(gnn_ckpt, mode, commit, device, dtype)
            if db.contains(config) and not rerun_md:
                log(f"Configuration for {name} (mode '{mode}') already exists in database; skipping.")
                continue

            if trained is None:
                seed_everything(TRAIN_OPTIONS["seed"])
                log(f"starting training of {name}")
                trained = train_eval_franken(gnn_config=gnn_config, verbose=verbose, **TRAIN_OPTIONS)
                db.set_checkpoint(gnn_ckpt, trained)

            if mode == LAMMPS_MLIAP_MODE:
                assert lammps_bin is not None
                bench_info = benchmark_lammps_mliap(trained, md_data, gnn_config, device, lammps_bin)
            else:
                bench_info = benchmark_torch(trained, mode, md_data, gnn_config, device, dtype=dtype)
                
            if "md_exception" in bench_info and bench_info["md_exception"]:
                log(f"{name} {mode} error: ")
                log(bench_info["md_exception"])

            if save_on_error or "md_exception" not in bench_info or (not bench_info["md_exception"]):
                entry = db.add(config, bench_info | trained.info)
                #print(entry)
            else:
                log("Skipped adding entry to results DB")

            log(f"Finished experiments for {name} - {mode}...")
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-path", type=str, required=True)
    parser.add_argument(
        "--lammps-bin",
        type=str,
        default=os.environ.get("LAMMPS_BIN"),
        help="LAMMPS executable built with KOKKOS and ML-IAP python support. "
             "Defaults to $LAMMPS_BIN; if unset, the LAMMPS ML-IAP benchmark is skipped.",
    )
    parser.add_argument("--save-on-error", action="store_true")
    parser.add_argument("--rerun-md", action="store_true")
    args = parser.parse_args()
    if args.lammps_bin is None:
        warnings.warn("No LAMMPS binary given: skipping the LAMMPS ML-IAP benchmark.")
    print(f"Starting run with DB path: {args.db_path}")
    run(args.db_path, args.lammps_bin, save_on_error=args.save_on_error, rerun_md=args.rerun_md)
