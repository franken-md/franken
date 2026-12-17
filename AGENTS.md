# AGENTS.md

## Project overview

Franken fine-tunes atomistic foundation models for interatomic potentials using
random features. The default installation includes MACE. The `metatomic` extra
adds PET/UPET support under the `pet` backbone name. Inference integrations
include ASE, LAMMPS, Metatomic, and TorchSim.

Franken requires Python 3.12 or newer and PyTorch 2.5 or newer.
[Test CI](.github/workflows/CI.yaml) runs Python 3.12 and 3.13 with PyTorch 2.10
on Ubuntu. Use [pyproject.toml](pyproject.toml) for current dependencies, extras,
entry points, and tool configuration.

## From training to inference

`franken.autotune` builds a [FrankenPotential](franken/rf/model.py) from a
pretrained backbone and fits a random-feature head on the backbone's atomic
descriptors. The trainer saves the selected fit as `best_ckpt.pt`. This
checkpoint contains the fitted head, feature scaling, atomic energy shifts,
and the backbone configuration. It references the original backbone by registry
ID or path, so keep that backbone available when loading or exporting the model.

Use `FrankenPotential.load(...)` for direct Python inference. The same trained
checkpoint can also be loaded or exported for each compatible interface below.
Inference wrappers in [`franken/calculators/`](franken/calculators/)
adapt the simulator's structures and neighbor lists to Franken's
[`Configuration`](franken/data/base.py) and translate predictions into the
interface's expected outputs. The shared prediction logic lives in
`FrankenPotential`.

| Interface | How it uses the checkpoint |
| --- | --- |
| [ASE](docs/topics/interface_ase.md) | `FrankenCalculator` attaches to `ase.Atoms` and accepts a checkpoint path or a loaded model. |
| [TorchSim](docs/topics/interface_torchsim.md) | `FrankenTorchSimModel` accepts a checkpoint path or a loaded model and evaluates batched simulation states. |
| [Metatomic](docs/topics/interface_metatomic.md) | `franken.wrap_metatomic` exports a MACE or PET/UPET checkpoint as `*-metatomic.pt` for compatible ASE and LAMMPS clients. |
| [MACE-LAMMPS](docs/topics/interface_mace_lammps.md) | `franken.wrap_mace_lammps` exports `*-lammps.pt` for the MACE fork of LAMMPS. The documented workflow uses a MACE backbone. |

See the [interfaces overview](docs/topics/interface_overview.md) for deployment
requirements and links to the individual guides.

## Installation and development setup

- For user installations, follow the [agent setup guide](docs/agent-setup.md).
  It covers PyPI and local checkouts, Conda/Mamba and uv, CUDA selection, and
  verification on HPC and offline compute nodes. The
  [installation page](docs/topics/intro_installation.md) is the user-facing
  reference.
- For an editable development checkout, run `python -m pip install -e ".[develop]"`
  in an isolated environment. For the main CI test coverage, use
  `python -m pip install -e ".[develop,metatomic,torch-sim]"`. CI provisions the
  environment with [.github/install_cache.sh](.github/install_cache.sh) and
  installs the checkout with pip.
- With uv, run `uv sync --locked --extra develop` and add `--extra metatomic` for
  PET/Metatomic coverage and `--extra torch-sim` for TorchSim coverage. Refresh
  `uv.lock` with `uv lock` when intentionally changing dependencies and verify
  it with `uv lock --check`.
- Match `cupy-cu12` or `cupy-cu13` to the PyTorch CUDA family for the low-memory
  solver. The matching `cueq-cu12` and `cueq-cu13` extras support MACE inference
  only. MACE training uses e3nn. For GPU TorchSim on a CUDA 12 driver, check the
  Warp wheel as described in the agent setup guide.

## Tests, lint, and documentation

- Run the relevant pytest target while iterating. The full CI command is
  `pytest -v --color=yes tests/`. [tests/conftest.py](tests/conftest.py) seeds each
  test and ensures `mace_mp/small` is cached before test collection. Set
  `FRANKEN_CACHE_DIR` to reuse an existing cache. The test default is
  `tests/.franken`. CUDA-specific cases skip or xfail where appropriate.
- Run `ruff check --output-format=github .` and `black --check --verbose .`.
  Black targets Python 3.12, uses an 88-character line length, and is scoped to
  `franken/`. Ruff targets Python 3.12, checks `pyproject.toml` and `franken/**/*.py`,
  and excludes `franken/utils/hostlist.py`. Pre-commit uses the hooks in
  [.pre-commit-config.yaml](.pre-commit-config.yaml).
- For documentation, install `.[docs,metatomic]` and make Pandoc available for
  notebook rendering. Build with `make -C docs html` locally. The
  [docs workflow](.github/workflows/rtd.yaml) uses `sphinx-build docs _build`.
- For packaging or dependency changes, use the
  [installation workflow](.github/workflows/installation.yaml) as a reference.
  It builds a candidate wheel and exercises pip and uv installs, dependency
  checks, optional integrations, and a small MACE training run.
- For LAMMPS/Metatomic changes, see the
  [LAMMPS workflow](.github/workflows/lammps-metatomic.yaml). It runs
  `bash tests/lammps/metatomic/train_and_compile.sh` from the repository root,
  then `lmp -i lammps_metatomic.in` from `tests/lammps/metatomic/` in an
  environment with `lammps-metatomic`.

## Publishing a PyPI release

The release mechanism lives in [CI.yaml](.github/workflows/CI.yaml). Hatch reads
the version from [franken/__init__.py](franken/__init__.py).

1. Review the intended release changes and check test and installation CI.
   Use `hatch version` to read the current version and `hatch build` to build a
   local wheel and source distribution when checking package contents.
2. For an authorized release, make sure the head commit pushed to `main`
   contains `[release]` in its message. With a squash merge, check the final
   commit message. Use these markers in the commit subject.

   | Markers | Version change |
   | --- | --- |
   | `[release]` | Patch bump |
   | `[release] [Minor]` | Minor bump |
   | `[release] [Major]` | Major bump |
   | `[release] [Minor] [RC]` | Start the next minor release at `rc1` from a stable version |
   | `[release] [Major] [RC]` | Start the next major release at `rc1` from a stable version |
   | `[release] [RC]` | Advance the current release candidate |
   | `[release] [Final]` | Promote the current release candidate to its stable version |

   The build job stops before bumping on an invalid combination. During a
   release candidate it accepts only `[RC]` and `[Final]`. From a stable
   version it rejects `[RC]` alone and `[Final]`.

3. After the test matrix passes, the build job bumps `franken/__init__.py`,
   pushes the version commit and a tag such as `0.9.0` or `0.9.0rc1`, then runs
   `hatch build` and uploads the `dist-files` artifact. The publish job uses the
   `pypi` GitHub environment and [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
   Both jobs run from the qualifying push to `main`.
4. Verify the tag, successful publish job, and wheel and source distribution on
   [PyPI](https://pypi.org/project/franken/). In a fresh environment, check
   that `python -m pip install "franken==<version>"` installs the published version.
   If preparing GitHub release notes, use the published tag and the categories
   in [.github/release.yml](.github/release.yml).
   Review breaking changes and add migration guidance where applicable.

If the run fails after the bump, check `main`, the tag, and any files already on
PyPI before retrying. If only publishing failed and the expected artifacts are
available with no files uploaded, rerun the `publish` job from the original run.
[GitHub job reruns](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs)

## Repository map and contribution conventions

- [`franken/backbones/`](franken/backbones/) contains the model registry,
  checkpoint helpers, and MACE and PET wrappers.
- [`franken/autotune/`](franken/autotune/) contains `franken.autotune` and its
  training configuration. [`franken/rf/`](franken/rf/) and
  [`franken/trainers/`](franken/trainers/) contain the potential, random-feature
  heads, and training solvers.
- [`franken/calculators/`](franken/calculators/) contains inference wrappers.
  [`franken/data/`](franken/data/), [`franken/datasets/`](franken/datasets/), and
  [`franken/metrics/`](franken/metrics/) contain data handling, bundled data,
  and metrics.
- [`tests/`](tests/) contains regression tests and LAMMPS fixtures.
  [`docs/`](docs/) contains Sphinx topics, notebooks, and the API and CLI reference.
- Follow the existing dataclass-based configs, type hints, and `franken` logger.
  Keep changes scoped, add or update targeted tests for behavior changes, and
  update the docs for public API or CLI changes. Keep downloaded checkpoints,
  experiment output, and generated build artifacts out of commits.
