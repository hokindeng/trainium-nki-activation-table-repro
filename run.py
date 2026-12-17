#!/usr/bin/env python3
"""Scalar-engine activation functions (nisa.activation with reciprocal, rsqrt, exp, sin, arctan):
nki.simulate computes them in host float maths (about 0.5 ULP), the device uses tables that are
up to tens of thousands of ULP off. A kernel validated in nki.simulate does not see this error.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, W = 128, 2048
OPS = {"reciprocal": nl.reciprocal, "rsqrt": nl.rsqrt, "exp": nl.exp, "sin": nl.sin, "arctan": nl.arctan}


def act(op):
    @nki.jit
    def k(x):
        a = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
        b = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=a, src=x)
        nisa.activation(dst=b, data=a, op=OPS[op])
        out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=b)
        return out
    return k


def main():
    trn.header("activation tables: device vs nki.simulate, both against correctly rounded float32")
    rng = np.random.default_rng(1717)

    def log_uniform(lo, hi, sign=False):
        v = (2.0 ** rng.uniform(lo, hi, (P, W))).astype(np.float32)
        if sign:
            v *= np.where(rng.random(v.shape) < 0.5, -1, 1).astype(np.float32)
        return v

    jobs = [("reciprocal", log_uniform(-40, 40, True), lambda x: 1 / x, "2^-40 <= |x| <= 2^40"),
            ("rsqrt", log_uniform(-64, 64), lambda x: 1 / np.sqrt(x), "2^-64 <= x <= 2^64"),
            ("exp", rng.uniform(-80, 88.7, (P, W)).astype(np.float32), np.exp, "-80 <= x <= 88.7"),
            ("sin", rng.uniform(-np.pi, np.pi, (P, W)).astype(np.float32), np.sin, "-pi <= x <= pi"),
            ("arctan", rng.uniform(0, 1, (P, W)).astype(np.float32), np.arctan, "0 <= x <= 1")]
    dev = trn.Device(0)
    worst = 0
    print(f"{'function':11s} {'domain':22s} {'device max ULP':>15s} {'sim max ULP':>12s}   worst device input -> device / exact")
    for name, x, ref, dom in jobs:
        k = act(name)
        exact = ref(x.astype(np.float64)).astype(np.float32)
        sim = np.asarray(trn.simulate(k, x))
        neff, _ = trn.compile_trn2(k, x)
        got = dev.run(neff, {"x": x})["output_0"]
        u_dev, u_sim = trn.ulp_diff(got, exact), trn.ulp_diff(sim, exact)
        if name in ("sin",):                       # ULP is meaningless near the zero crossing
            near0 = np.abs(exact) < 1e-3
            u_dev, u_sim = np.where(near0, 0, u_dev), np.where(near0, 0, u_sim)
        i = np.unravel_index(int(u_dev.argmax()), u_dev.shape)
        print(f"{name:11s} {dom:22s} {int(u_dev.max()):15d} {int(u_sim.max()):12d}   {x[i]!r} -> {got[i]!r} / {exact[i]!r}")
        worst = max(worst, int(u_dev.max()) - int(u_sim.max()))
    print("\nnki.simulate reports ~1 ULP for every function; the device's table error is not visible there.")
    return trn.verdict(worst > 4, "device table error is far larger than nki.simulate shows")


if __name__ == "__main__":
    sys.exit(main())
