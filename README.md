# KZM Perversion

CUDA simulator for *Dynamics of Symmetry Breaking and Defect Generation in a Single Ideal Motorized Chromosome as It Undergoes Mitosis*.

## Binding-rate ramp

The [CUDA simulator](simulation/activation_ramp/) varies the binding parameter $k_b$ from 0 to 1 in equal steps. Both binding channels use the same value (`ksb = klb = kb`). The kick activities stay fixed at $\kappa_{\mathrm{I}} = 0.025$ and $\kappa_{\mathrm{II}} = 0.005$ throughout each run. The [previous version](https://github.com/CaOaC/KZM/tree/v1.0.0) varied motor activity instead.

The four runs start from the same [5,000-bead conformation](simulation/activation_ramp/initial/N5000.txt) and use distinct dynamics seeds. Each rate has one trajectory. A KMC cycle lasts 10 time units. After a delay of 5,000 cycles, the first increment occurs at $t=60{,}000$ and subsequent increments are 10,000 time units apart. For $n$ increments, the value after update $j$ is $j/n$.

| Index | Steps | Mean rate per time unit | Time at $k_b=1$ | End time |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 550 | 1.81818e-7 | 5,550,000 | 5,551,000 |
| 1 | 184 | 5.43478e-7 | 1,890,000 | 1,891,000 |
| 2 | 55 | 1.81818e-6 | 600,000 | 601,000 |
| 3 | 6 | 1.66667e-5 | 110,000 | 111,000 |

## Build

Use an NVIDIA GPU, a compatible driver, CUDA Toolkit with `nvcc` and cuRAND, a C++17 host compiler, zlib development files and Python 3.8 or later. The Python runner uses the standard library.

```bash
git clone https://github.com/CaOaC/KZM.git
cd KZM/simulation/activation_ramp
```

On Linux, run `make ARCH_SM=80` with GNU Make. Adjust `ARCH_SM` to your GPU's compute capability without the decimal point. Run `make clean` before changing architectures.

On Windows, open an x64 Visual Studio 2022 developer shell. Set `ZLIB_ROOT` to the folder containing `include/zlib.h` and `lib/zlibstatic.lib` (default: `%CONDA_PREFIX%\Library`). Set `CUDA_ARCH` if your GPU needs a target other than `86`. Run `.\build_windows.cmd` in PowerShell.

## Run

From `simulation/activation_ramp`, generate the plan, run a short GPU check for all four rates, then run the fastest full trajectory:

```bash
python ramp.py plan
python ramp.py preflight
python ramp.py run --index 3
```

Use `python3` if needed. Select indices 0, 1 or 2 for the slower ramps. The runner refuses to overwrite an existing run. To use the lower activities, set `KI, KII = 0.0025, 0.0005` in [ramp.py](simulation/activation_ramp/ramp.py). Use a fresh output directory for a new batch. Regenerate [params.tsv](simulation/activation_ramp/params.tsv) with `plan` and repeat `preflight` after changing the configuration or executable. The TSV is a generated record, not the configuration file.

For Slurm, set any required partition, account and time limits in the two `.sbatch` files. Load your CUDA and Python environment or export `KZM_ENV` as the absolute path to a shell setup script available on all nodes. In a fresh checkout, run `bash submit.sh` to build and submit the GPU preflight followed by the four dependent array tasks. Job IDs go to `submission.txt`.

## Read the output

Each `runs/00000X/` contains `params_used.tsv`, `command.json` and the following files:

| File | Contents |
| --- | --- |
| `Output/kb_vs_time.txt` | Cycle, time, fixed kick activities, both binding parameters and event (`initial`, `frame` or `update`). |
| `Output/trajectory_*.part*.dump.gz` | Compressed frames with bead IDs, types, coordinates, kick counts and periodic images. Keep each part and its `.ready` marker until verification finishes. |
| `DONE.json` | Run parameters, input checksum and validation results. Written after checking the time schedule, initial state, finite coordinates and frame count. |

Frames are saved every 1,000 time units. At equal times the frame is saved **before** the update. For index 3 the frame at 60,000 still has $k_b=0$; the first nonzero frame is at 61,000. The last of 112 frames is the only one at $k_b=1$.

## Original activity-ramp demo (v1.0.0)

<p align="center">
  <img src="./assets/dynamics-trajectory.gif" width="480" alt="Three simulated chromosome copies fold and develop red and blue domains of opposite handedness">
</p>

This animation illustrates the original activity ramp, not the binding-rate runs above. Three simulated chromosome copies develop domains of opposite handedness during finite-rate activation. Red and blue indicate the two local handedness states. The white segment at the top marks the region where computing local chirality would require beads beyond the chain end. [Download the original MP4](assets/dynamics-trajectory.mp4?raw=true).

## 🧾 Information

Using a motorized polymer model of mitotic chromosome folding, the study shows how the rate of condensin activation governs the formation of perversions, the boundaries between left- and right-handed helical domains. The mean number of perversions formed during early ordering follows a Kibble–Zurek power law for slow activation and approaches a plateau for rapid activation. Higher motor activity slows perversion motion and turnover, allowing the defects to persist. Perversion sites are also associated with weaker helical order, layer misalignment, and local knotting.

### Citation

Zhiyu Cao, Chaoqun Du, Zhonghuai Hou, and Peter G. Wolynes. “Dynamics of Symmetry Breaking and Defect Generation in a Single Ideal Motorized Chromosome as It Undergoes Mitosis.” Manuscript, 14 November 2026.
