# SPDX-License-Identifier: GPL-3.0-only
"""Run an offline spectral check on synthetic examples or a committed k-pair."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def synthetic_case(name):
    """Return (target, prediction, physical overlap, joint filling) in eV."""
    if name == "fixture":
        s = np.array([[1., .2], [.2, 1.]])
        energies = np.array([[-2., 1.], [-1., 2.]])
        metric = np.array([1.2, .8])
    elif name in ("plus", "minus", "high"):
        s = np.eye(10)
        s[-2:, -2:] = [[1., .999], [.999, 1.]]
        energies = np.array([[-9., -7., -5., -3., 0., 1., 3., 5., 7., 10.],
                             [-10., -8., -6., -4., -2., 2., 4., 6., 8., 9.]])
        metric = np.array([1.] * 8 + [1.999, .001])
    else:
        raise ValueError("unknown synthetic case")
    modes = np.eye(len(s))
    modes[-2:, -2:] = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    target = (modes * (metric * energies)[:, None, :]) @ modes.T
    prediction = target.copy()
    if name != "fixture":
        axis = modes[:, -2 if name == "high" else -1]
        amplitude = .0101 if name == "plus" else -.0101
        prediction[0] += amplitude * np.outer(axis, axis)
    return target, prediction, s, len(s)


def main(argv=None):
    from hamgnn.models.nextham.spectral_diagnostics import diagnose, load_kpair

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", choices=["fixture", "plus", "minus", "high"], default="minus")
    inputs.add_argument("--kpair", type=Path, help="path to the published nhg-kpair-v1 JSON")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="new JSON file (stdout by default)")
    args = parser.parse_args(argv)
    if args.kpair is None:
        target, prediction, overlap, n = synthetic_case(args.case)
        identity = {"panel": "synthetic", "case": args.case}
    else:
        identity, target, prediction, overlap = load_kpair(args.kpair)
        n = identity["occupied"]
    matrices = [torch.as_tensor(x, device=args.device) for x in (target, prediction, overlap)]
    report = diagnose(*matrices, occupied=n)
    result = json.dumps({"input": identity, "diagnostics": report}, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(result, file=stream)
    else:
        print(result)


if __name__ == "__main__":
    main()
