# Activation tables (reciprocal, rsqrt, exp): device error far larger than nki.simulate shows

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nisa.activation` with `nl.reciprocal`, `nl.rsqrt`, `nl.exp`, `nl.sin`, `nl.arctan`, compared against correctly rounded float32. `nki.simulate` evaluates them in host float maths (0 to 2 ULP). On the device the Scalar-engine tables are up to 124 ULP off (reciprocal), 21,295 ULP (rsqrt, at the ends of the range) and 22 ULP (exp). The compiled-program simulation does model the tables; `nki.simulate` does not.

## Expected

`nki.simulate` should model the table error (as the compiled-program simulation already does), and the documentation should give the accuracy per function and input range.

## Why it matters

A kernel that meets its accuracy target in `nki.simulate` can miss it by orders of magnitude on the device, for example any normalisation through `rsqrt`.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
activation tables: device vs nki.simulate, both against correctly rounded float32
function    domain                  device max ULP  sim max ULP   worst device input -> device / exact
reciprocal  2^-40 <= |x| <= 2^40               124            0   np.float32(-1.975516e+11) -> np.float32(-5.061915e-12) / np.float32(-5.0619686e-12)
rsqrt       2^-64 <= x <= 2^64               21295            1   np.float32(5.1873386e+18) -> np.float32(4.384728e-10) / np.float32(4.3906387e-10)
exp         -80 <= x <= 88.7                    22            2   np.float32(79.71147) -> np.float32(4.1519566e+34) / np.float32(4.151951e+34)
sin         -pi <= x <= pi                       1            1   np.float32(-0.6601254) -> np.float32(-0.6132159) / np.float32(-0.61321586)
arctan      0 <= x <= 1                          3            2   np.float32(0.06252792) -> np.float32(0.06244661) / np.float32(0.06244662)

nki.simulate reports ~1 ULP for every function; the device's table error is not visible there.

VERDICT: REPRODUCED -- device table error is far larger than nki.simulate shows
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
