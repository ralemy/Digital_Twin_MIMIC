"""R2 tests (r2_plan.md 4.3). Run: R2_DATA=... python article_orchestration/r2/tests/test_r2.py [rep] [archive_naive_npz]
  1. adapter round trip: destandardize(standardize(x)) == x
  2. change-target round trip: a model whose head outputs 0 forecasts the last measured value
  3. persistence through the adapter (change target, zero head) reproduces the archived naive
     forecasts for every variable measured in the observation window (a never-measured variable is
     the training mean in the adapter and the training median in the naive baseline; counted)
  4. every architecture runs forward and backward with and without exogenous inputs, output (B, 24)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import ARCH, Adapter, R2Forecaster  # noqa: E402


TOL = 1e-4   # the models compute in float32 (as the experiment's LSTM): ~1e-7 relative on values up to ~250

class _Zero(torch.nn.Module):
    def forward(self, y, m, ex):
        return torch.zeros(y.shape[0], 24)


def main():
    rep = sys.argv[1] if len(sys.argv) > 1 else "L1"
    d = np.load(Path(os.environ["R2_DATA"]) / f"{rep}.npz")
    ad = Adapter(d["norm_mean"], d["norm_std"])
    X = d["X_obs"]
    ok = True

    rt = ad.destandardize(ad.standardize(X))
    t1 = np.allclose(rt[~np.isnan(X)], X[~np.isnan(X)], rtol=0, atol=1e-9)
    print("1 adapter round trip:", "PASS" if t1 else "FAIL")
    ok &= t1

    test = d["split"] == "test"
    f = R2Forecaster("nbeats", {"target": "change", "exog": False}, ad, d["valid_range"], 42)
    f.nets = [_Zero() for _ in range(X.shape[2])]
    pers = f._predict_raw(X[test])
    measured = ~np.all(np.isnan(X[test]), axis=1)                           # (n, V)
    last = np.array([[x[~np.isnan(x[:, v]), v][-1] if m else np.nan for v, m in enumerate(mm)]
                     for x, mm in zip(X[test], measured)])
    t2 = np.allclose(pers[:, 0, :][measured], last[measured], rtol=0, atol=TOL) and \
        np.allclose(pers[:, :, :][~measured[:, None, :].repeat(24, 1)],
                    np.broadcast_to(d["norm_mean"], pers.shape)[~measured[:, None, :].repeat(24, 1)], rtol=0, atol=TOL)
    print("2 change-target round trip (zero head = last measured value; never measured = training mean):",
          "PASS" if t2 else "FAIL", f"(max abs diff {np.nanmax(np.abs(pers[:, 0, :][measured] - last[measured])):.2e}, float32)")
    ok &= t2

    arch_path = sys.argv[2] if len(sys.argv) > 2 else None
    if arch_path:
        nv = np.load(arch_path)["y_pred"]
        mm = np.broadcast_to(measured[:, None, :], nv.shape)
        t3 = np.allclose(pers[mm], nv[mm], rtol=0, atol=TOL)
        print(f"3 persistence through the adapter == archived naive on measured variables: {'PASS' if t3 else 'FAIL'} "
              f"(max abs diff {np.max(np.abs(pers[mm] - nv[mm])):.2e}; never-measured patient-variables "
              f"{int((~measured).sum())} of {measured.size}, filled differently by design)")
        ok &= t3

    torch.manual_seed(0)
    B, V = 8, X.shape[2]
    y, m = torch.randn(B, 24), torch.ones(B, 24)
    for name, cls in ARCH.items():
        for n_exog in ([0] if name == "patchtst" else [0, 2 * (V - 1)]):
            ex = torch.randn(B, 24, n_exog) if n_exog else None
            kw = {"stacks": "interpretable"} if name == "nbeats" else {}
            for extra in ([{}, kw] if kw else [{}]):
                net = cls(n_exog, **extra)
                out = net(y, m, ex)
                out.sum().backward()
                good = tuple(out.shape) == (B, 24) and torch.isfinite(out).all()
                print(f"4 {name} exog={n_exog} {extra or ''}: {'PASS' if good else 'FAIL'}")
                ok &= bool(good)
    print("ALL TESTS PASS" if ok else "TEST FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
