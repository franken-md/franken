# Install Franken with a coding agent

You are helping the user install Franken (version 0.9 and later) and verify that
it can train a small model. Run the setup commands, inspect the results, and
report what works. Default to MACE and ask whether the user also needs
[PET/UPET](https://lab-cosmo.github.io/upet/) backbones,
[Metatomic](https://docs.metatensor.org/) or
[TorchSim](https://torchsim.github.io/torch-sim/) inference, or optional
cuEquivariance acceleration. Franken supports cuEquivariance only for MACE
inference, where it can help with large systems.

This guide accompanies the human installation page at
`topics/intro_installation.html`, relative to this guide's URL. For a checkout,
its `pyproject.toml` and `.github/workflows/installation.yaml` describe the
version being installed. Do not assume an unreleased checkout is already on PyPI.

## 1. Inspect the environment and target hardware

Check the operating system, available Python versions, and project directory.
Inspect any existing `pyproject.toml`, `uv.lock`, or requirements file before
changing dependencies. Franken requires Python 3.12 or newer. Python 3.13 is a
suitable choice for a new environment.

- Honor the user's choice of environment or package manager, including an
  existing uv project. Otherwise check for both `conda` and `mamba` with
  `command -v conda` and `command -v mamba`. On a cluster, also check whether
  either is available as a module and follow the site's loading instructions.
  Prefer `mamba` if available, use `conda` otherwise, and fall
  back to an isolated `.venv` with pip if neither is available. Leave the system
  Python and GPU drivers alone.
- Look for HPC indicators such as a login node, scheduler commands or job
  variables, and environment modules. On HPC, ask the user to confirm the path
  before creating a new environment. Choose a filesystem accessible from the
  target compute nodes and account for site quotas and scratch retention.
- Default to CUDA-enabled PyTorch and matching CuPy when the target has a
  compatible NVIDIA GPU, unless the user requests CPU-only or opts out of CuPy.
  Keep an existing PyTorch build if it meets the target and dependency
  requirements. Use the explicit CPU recipe when the target is CPU-only.
- On a cluster, `nvidia-smi` may be missing or show no GPUs on the login node.
  If you cannot inspect the target GPU and driver and the setup is not explicitly
  CPU-only, ask the user for access to a GPU compute node through the site
  scheduler. Run `nvidia-smi` there before choosing a CUDA build. Keep the CUDA
  choice and GPU verification pending if access is unavailable. Run training
  and GPU checks inside the appropriate allocation.
- Unless the user asked for a particular checkout, check the released versions
  in the `releases` field of https://pypi.org/pypi/franken/json (also listed at
  https://pypi.org/project/franken/#history). If a pre-release such as
  `0.9.0rc1` is newer than the latest stable release, ask the user whether to
  install the pre-release or the latest stable release. pip and uv skip
  pre-releases unless the requirement names one, so pin the chosen pre-release
  explicitly, for example `"franken[cupy-cu12]==0.9.0rc1"`. This guide applies
  to Franken 0.9 and later. If the latest stable release is older, tell the
  user, and follow that version's documentation if they choose it.

Examples below use POSIX shell paths. Adapt activation and executable paths for
Windows. Activate the selected environment before using `python` or
`franken.autotune`; in uv projects use `uv run python` and `uv run franken.autotune`.
If each command runs in a new non-interactive shell, activation does not persist
between commands, and `conda activate` or `mamba activate` can fail without
shell initialization. In that case call the environment's executables by
absolute path, such as `/path/to/env/bin/python`, or use
`conda run -p /path/to/env`. Do not run `conda init` or edit the user's shell
startup files only to make activation work.

## 2. Prepare the environment

### Conda or Mamba

For a new local environment using Conda, run:

```bash
conda create -n franken python=3.13 pip
conda activate franken
```

On HPC, use `conda create --prefix /confirmed/path python=3.13 pip` and
`conda activate /confirmed/path` with the path the user approved. If using
Mamba, substitute `mamba create` and `mamba activate` in these commands.
After activation, use the pip recipes in section 4.

### venv and pip

Use the selected Python executable to create the environment, for example:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### uv

For a new project:

```bash
uv init --bare --python 3.13 my-franken-project
cd my-franken-project
```

For an existing environment or project, skip creation. Choose the extras and
PyTorch build before installing Franken so the resolver uses the intended build
from the start.

### All environments

On HPC, adapt the venv creation and activation commands to the confirmed path.
For uv, set `UV_PROJECT_ENVIRONMENT` for setup and later commands if the confirmed
environment path differs from the project's `.venv`.

If the user asked to install a particular checkout, use its local path in place
of `franken` in the install command, for example `"/path/to/franken[cupy-cu12]"`.

## 3. Select only the extras the user needs

Use these requirement names with `python -m pip install` or `uv add`:

| Requirement | Purpose |
|---|---|
| `franken[metatomic]` | PET/UPET backbones through Metatomic and Metatrain |
| `franken[torch-sim]` | TorchSim interface dependencies |
| `franken[cueq-cu12]` | Optional cuEquivariance for MACE inference with CUDA 12 |
| `franken[cueq-cu13]` | Optional cuEquivariance for MACE inference with CUDA 13 |
| `franken[cupy-cu12]` | CuPy binary wheels and CUDA 12 components for the low-memory solver |
| `franken[cupy-cu13]` | CuPy binary wheels and CUDA 13 components for the low-memory solver |

Combine the selected extras in the Franken requirement in section 4, for
example `"franken[cupy-cu12,metatomic,torch-sim]"`. `metatomic-torch` declares
an upper bound on PyTorch. If the resolver reports a conflict with the pinned
version, choose a compatible version with the same build tag for pip. For uv,
`torch>=2.5` lets the resolver choose a compatible version from the configured
index.

Do not loosen a deliberately required version without understanding the other
project dependencies. Use a separate environment when requirements conflict.
MACE 0.3.17 requires e3nn 0.4.4. Do not override upstream dependency constraints,
use `--no-deps` to conceal conflicts, or maintain a patched MACE/cuEquivariance.

## 4. Install Franken with the selected PyTorch build

These recipes target Linux x86-64. For other platforms, consult the
[PyTorch installer](https://pytorch.org/get-started/locally/).

Use the GPU model and NVIDIA driver version from `nvidia-smi` on the target
machine to choose the build. Its `CUDA Version` field shows the latest CUDA
version the driver supports. Check that the selected PyTorch wheel and CuPy
runtime components support the driver and GPU architecture. Use `cupy-cu12`
with a CUDA 12 PyTorch build or `cupy-cu13` with a CUDA 13 build. When reusing an
existing PyTorch build, read its CUDA family from `torch.version.cuda`.
The CUDA 12.6 build still covers older GPUs such as V100 but has no kernels for
Blackwell GPUs; use the CUDA 13.0 build for Blackwell.
See [NVIDIA's CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)
and the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).

Include the matching CuPy extra in the CUDA recipes unless the user opts out.
Add `cueq-cu12` or `cueq-cu13` only if the user requested cuEquivariance for
MACE inference and the target GPU supports it.

### Conda, Mamba, or venv with pip

CPU-only:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.14.1+cpu" franken
```

CUDA 12.6 with binary CuPy:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    "torch==2.14.1+cu126" "franken[cupy-cu12]"
```

CUDA 13.0:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.14.1+cu130" "franken[cupy-cu13]"
```

Keep the explicit PyTorch build tag when adapting a pip recipe. Pip considers
candidates from all configured indexes, so `--extra-index-url` alone can select
a different build. Verify availability and compatibility before substituting
versions. See the [pip install documentation](https://pip.pypa.io/en/stable/cli/pip_install/).

### uv recipes

To select a particular build, merge the following into the uv project's
`pyproject.toml`, avoiding duplicate tables:

```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch" }
```

For CPU-only use:

```bash
uv add "torch>=2.5" franken
```

For CUDA 12.6, change the URL to `https://download.pytorch.org/whl/cu126` and run:

```bash
uv add "torch>=2.5" "franken[cupy-cu12]"
```

For CUDA 13.0, use `https://download.pytorch.org/whl/cu130` and run:

```bash
uv add "torch>=2.5" "franken[cupy-cu13]"
```

The explicit index applies only to PyTorch; other packages come from PyPI.
Keep this configuration when adding extras later. See
https://docs.astral.sh/uv/guides/integration/pytorch/ for the upstream explanation.

### TorchSim and NVIDIA Warp on CUDA 12 drivers

The `torch-sim` extra pulls in NVIDIA Warp (`warp-lang`). Recent PyPI wheels
use CUDA 13 and can report an insufficient CUDA driver version on a GPU node
whose driver supports up to CUDA 12, even when PyTorch can use the GPU.
For that target, check the resolved Warp version with `python -m pip show warp-lang`
or `uv pip show warp-lang`. If the selected wheel uses CUDA 13, install the
`+cu12` wheel for the same Warp version and target platform from the
[NVIDIA Warp GitHub releases](https://github.com/NVIDIA/warp/releases). If that
release has no matching wheel, select a release that provides one and satisfies
TorchSim's dependency constraints.

Pass the wheel URL or downloaded wheel path to `python -m pip install` or
`uv add`. In a uv project, `uv add` records the wheel source for future syncs.
For an offline GPU node, stage the wheel and install it on the networked node
or include it in the local wheelhouse.

### Compute nodes without internet access

After identifying the target GPU and driver, use a networked node permitted by
the site to install into the confirmed shared environment or stage compatible
packages using the site's mirror, package cache, or a local wheelhouse. Match
the compute node's platform and Python version and include dependencies for the
selected PyTorch and CuPy builds. Activate the same environment in the compute
allocation and run the checks there. For a uv project already synced on a
networked node, use `uv run --offline --no-sync` for the checks.

Also download the MACE checkpoint before going offline. Set `FRANKEN_CACHE_DIR`
to a writable shared directory on both nodes and run
`franken.backbones download --model_name mace_mp/small` from the installed
environment on the networked node. In a uv project, use
`uv run franken.backbones download --model_name mace_mp/small`.

### GPU-specific checks

- Check `torch.__version__`, `torch.version.cuda`, and
  `torch.cuda.is_available()` in the selected environment. Confirm the build
  matches the selected CUDA family. For a CUDA setup, run a small PyTorch GPU
  operation on the target node and, if installed, a small CuPy GPU operation
  such as `cupy.arange(4).sum().item()`. Use a GPU allocation on a cluster.
- When TorchSim is installed for GPU use, initialize Warp and allocate a small
  array on the target GPU. Use `uv run python` in a uv project.

  ```bash
  python -c 'import warp as wp; wp.init(); print(wp.zeros(1, device="cuda:0").numpy())'
  ```

- Select one CUDA family for both CuPy and cuEquivariance extras. Install only
  one CuPy distribution: `cupy-cuda12x` and `cupy-cuda13x` provide the same module.
  Franken's `cupy-cu12` and `cupy-cu13` extras install the corresponding binary
  distribution with `[ctk]`, which installs CUDA components
  as Python wheels, but still require a compatible NVIDIA driver.
- cuEquivariance is available **only for MACE inference**. MACE training and
  training feature maps use e3nn. Enable cuEquivariance on a compatible fitted
  MACE checkpoint with `FrankenCalculator(..., device="cuda", use_cueq=True)` or
  `FrankenPotential.load(..., map_location="cuda", use_cueq=True)`. Check that the
  installed Franken version exposes this API before using it.
- Native cuEquivariance 0.10 was tested on A100 with PyTorch 2.10/CUDA 12.6.
  cuEquivariance 0.10 wheels have no Volta/V100 kernels: on V100,
  `use_cueq=True` raises a `RuntimeError`, so keep the default e3nn backend.
  The first inference call may compile kernels; small configurations may be
  faster with e3nn. Do not promise every CUDA installation is accelerated.

## 5. Verify a real installation, including a training run

First check installed dependencies and imports:

```bash
python -m pip check
python -c "import franken, mace, torch; print(torch.__version__, torch.version.cuda)"
```

For uv, use `uv pip check` and prefix Python commands with `uv run`. Also import
any requested interfaces, such as `metatomic.torch`, `metatrain`, `torch_sim`,
`cuequivariance_torch`, or `cupy`. Do not install pip into a uv environment just
for the dependency check.

Run the following Python snippet with the environment's Python (or
`uv run python`). It executes the same tiny MACE autotune check used by
installation CI, forces CPU use to avoid occupying an unrelated GPU, verifies a
checkpoint was produced, and removes its temporary output:

```python
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

cli = Path(sysconfig.get_path("scripts")) / (
    "franken.autotune.exe" if os.name == "nt" else "franken.autotune"
)
with tempfile.TemporaryDirectory(prefix="franken-install-check-") as directory:
    subprocess.run(
        [
            str(cli), "--dataset-name", "test",
            "--backbone", "mace", "--mace.path-or-id", "mace_mp/small",
            "--rf", "gaussian", "--gaussian.num-rf", "16",
            "--gaussian.length-scale", "1", "--force-weight", "0.5",
            "--l2-penalty", "0.0001", "--jac-chunk-size", "2",
            "--run-dir", directory,
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    assert any(Path(directory).rglob("best_ckpt.pt")), "No fitted checkpoint produced"
print("Franken installation and MACE training check passed.")
```

The registered MACE checkpoint downloads on first use. A failed download is not
proof of a broken package: inspect the HTTP/network error and retry transient
failures. Do not disable TLS checks or substitute an unrelated backbone to hide
the problem. If network access blocks the training check, report installation
and training verification separately. The tiny dataset is an installation
check, not evidence of a physically accurate model.

## 6. Finish with a short, concrete report

Tell the user:

- Which environment/project and package manager to use, and the exact command
  for running Franken next time.
- Installed Franken, MACE, PyTorch and selected extra versions, including the
  CPU/CUDA build and whether GPU execution was actually verified.
- Whether dependency checks, interface imports and the training check passed;
  explain any remaining blocker accurately.

Keep the working environment and useful model cache. Remove only temporary or
failed setup environments and diagnostic files you created; preserve the user's
files, checkpoints, settings and running jobs.
