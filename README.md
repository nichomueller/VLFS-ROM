# VLFS-ROM

Source code of the paper *Reduced order models for hydroelasticity problems on very large floating structures*, by N. Mueller and O. Colomés.

The repository contains the scripts that run the three numerical tests of the paper, each in the frequency and in the time domain. The results are not included: the scripts compute them from scratch.

## Contents

| Path | Description |
|---|---|
| `src/` | The Julia package `VLFSROM`: the tools shared by the tests, built on [GridapROMs](https://github.com/gridap/GridapROMs.jl) |
| `scripts/` | One script per simulation (see below) |
| `data/models/` | The Gmsh mesh of Test 2 |
| `Project.toml`, `Manifest.toml` | The Julia environment, with the exact version of every dependency |

A Julia package name cannot contain a hyphen, so the package is called `VLFSROM`, whereas the repository is `VLFS-ROM`.

## Installation

You need Linux, `git`, an internet connection and [Julia](https://julialang.org/downloads/) 1.13 (the environment was resolved with 1.13.0). With [juliaup](https://github.com/JuliaLang/juliaup):

```bash
juliaup add 1.13.0
juliaup default 1.13.0
```

**1. Create a folder and put the code in it.** Either clone the repository,

```bash
mkdir vlfs && cd vlfs
git clone https://github.com/nichomueller/VLFS-ROM.git
cd VLFS-ROM
```

or, if you received the code as an archive, extract it in the new folder and move to the directory that contains `Project.toml`. All the commands below are run from there.

**2. Activate the environment and install the dependencies.**

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The flag `--project=.` activates the environment of the current folder, and is needed in every command. `Pkg.instantiate()` installs the versions listed in `Manifest.toml`: do not run `Pkg.update()`, which would change them.

**3. Install the MPI launcher.**

```bash
julia --project=. -e 'using MPI; MPI.install_mpiexecjl()'
export PATH="$HOME/.julia/bin:$PATH"
```

This installs `mpiexecjl`, which launches the MPI library used by Julia. On a cluster you may prefer the system's MPI: see the [MPI.jl documentation](https://juliaparallel.org/MPI.jl/stable/configuration/).

**4. Check the installation.**

```bash
julia --project=. -e 'using VLFSROM'
```

## Running the tests

Each script is run with a fixed number of MPI processes, which must match the mesh partition set on its last lines:

```bash
mpiexecjl --project=. -n 4 julia --project=. scripts/KhabakhpashevaFreq.jl
```

| Test | Domain | Scripts, in this order | Processes | Output folder |
|---|---|---|---|---|
| 1: beam with elastic joint | frequency | `KhabakhpashevaFreq.jl` | 4 | `data/khaba_freq` |
| | time | `KhabakhpashevaFreqNewmark.jl`, then `KhabakhpashevaTime.jl` | 4 | `data/khaba_time` |
| 2: beam on an irregular sea bed | frequency | `LiuFreq.jl` | 4 | `data/liu_freq_material` |
| | time | `LiuFreqNewmark.jl`, then `LiuTime.jl` | 4 | `data/liu_time_material` |
| 3: floating plate (3D) | frequency | `YagoFreqNewmark.jl` | 32 | `data/yago_freq_newmark` |
| | time | `YagoFreqNewmark.jl`, then `YagoTime.jl` | 32 | `data/yago_time_material` |

**The order matters for the time-domain tests.** As explained in the paper, the time-domain snapshots are not computed by time marching, but reconstructed from frequency-domain ones. These are computed by the `*FreqNewmark.jl` scripts, which solve the frequency problem obtained by replacing the time derivatives with their Newmark counterparts, so that the reconstruction is exactly the periodic solution of the time-discrete problem. They write to `data/*_freq_newmark`, where the `*Time.jl` scripts read them. For Test 3, `YagoFreqNewmark.jl` also produces the frequency-domain results, and needs to be run only once.

The full sequence is therefore:

```bash
# Test 1
mpiexecjl --project=. -n 4 julia --project=. scripts/KhabakhpashevaFreq.jl
mpiexecjl --project=. -n 4 julia --project=. scripts/KhabakhpashevaFreqNewmark.jl
mpiexecjl --project=. -n 4 julia --project=. scripts/KhabakhpashevaTime.jl

# Test 2
mpiexecjl --project=. -n 4 julia --project=. scripts/LiuFreq.jl
mpiexecjl --project=. -n 4 julia --project=. scripts/LiuFreqNewmark.jl
mpiexecjl --project=. -n 4 julia --project=. scripts/LiuTime.jl

# Test 3
mpiexecjl --project=. -n 32 julia --project=. scripts/YagoFreqNewmark.jl
mpiexecjl --project=. -n 32 julia --project=. scripts/YagoTime.jl
```

### Cost

- The paper's results were obtained on the Snellius supercomputer.
- Test 3 needs a cluster node with a large memory. One high-fidelity solve takes about 12 minutes on 32 processes, and 110 of them are needed. `YagoFreqNewmark.jl` saves the snapshots in batches, so an interrupted run can be resumed by launching it again.
- Julia compiles the code at every launch, on every process: expect several minutes before the first solve, during which nothing is printed. The compilation is excluded from the reported costs.

## Reading the results

For each tolerance, every script that builds a reduced model prints the mean relative error of the three fields (potential, free-surface elevation, structural deflection). The complete results are saved in `results/study.jld`, inside the output folder, next to a few plots. To read them:

```julia
# julia --project=.
using VLFSROM, GridapROMs, Serialization

study = deserialize("data/khaba_freq/results/study.jld")
for (tol,dims,perf) in zip(study.tolranks,study.dims,study.perfs)
  println("tolerance ",tol,": reduced dimensions ",dims,", errors ",perf.error)
  println(perf) # costs and speedups
end
```

Two remarks:

- The snapshots and their cost are cached in the output folder, and reused if the script is launched again. Delete the folder to start from scratch, in particular after changing the parameters of a test.
- The errors are reproducible up to small differences, since the parameters are sampled deterministically and the random seeds are fixed. The timings, and hence the speedups, depend on the machine.

## License

MIT, see [LICENSE](LICENSE).
