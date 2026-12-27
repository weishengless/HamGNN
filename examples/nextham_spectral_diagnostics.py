# SPDX-License-Identifier: GPL-3.0-only
"""Run an offline spectral check on synthetic examples or a committed k-pair."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def synthetic_case(name):
    """Return (target, prediction, physical overlap, joint filling) in eV."""
    if name == "strong-pq":
        target = np.stack([np.diag([-1., 1.])] * 2)
        prediction = target.copy()
        prediction[:, 0, 1] = prediction[:, 1, 0] = 2.
        return target, prediction, np.eye(2), 2
    if name == "inverted-qq":
        target = np.stack([np.diag([-10., -2., 1.]), np.diag([10., 11., 12.])])
        prediction = target.copy()
        prediction[0, 2, 2] = -3.
        prediction[0, 0, 2] = prediction[0, 2, 0] = 3.
        return target, prediction, np.eye(3), 2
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
    from hamgnn.models.nextham.spectral_diagnostics import (
        diagnose, diagnose_kpair, load_kpair, load_scored_kpair,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", default="minus",
                        choices=["fixture", "plus", "minus", "high", "strong-pq", "inverted-qq"])
    inputs.add_argument("--kpair", type=Path, help="path to the published nhg-kpair-v1 JSON")
    trust = parser.add_mutually_exclusive_group()
    trust.add_argument("--expected-record-sha256", help="independent digest for this exact score point")
    trust.add_argument("--score-receipt", type=Path, help="separately frozen B frames.jsonl")
    parser.add_argument("--receipt-sha256", help="independently pinned digest of the score file")
    parser.add_argument("--intent", type=Path, help="independent JSON sample and operand identity")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="new JSON file (stdout by default)")
    args = parser.parse_args(argv)
    selection = (args.score_receipt, args.receipt_sha256, args.intent)
    if any(x is not None for x in selection) and any(x is None for x in selection):
        parser.error("use --score-receipt, --receipt-sha256 and --intent together")
    if args.kpair is None:
        if args.expected_record_sha256 is not None or args.score_receipt is not None:
            parser.error("verification requires --kpair")
        verification = dict(verified=False, status="synthetic")
        target, prediction, overlap, n = synthetic_case(args.case)
        identity = {"panel": "synthetic", "case": args.case}
        report = diagnose(target, prediction, torch.as_tensor(overlap, device=args.device), occupied=n)
    else:
        if args.score_receipt is None:
            pair = load_kpair(args.kpair, expected_record_sha256=args.expected_record_sha256)
        else:
            pair = load_scored_kpair(args.kpair, receipt=args.score_receipt,
                                     receipt_sha256=args.receipt_sha256, intent=args.intent)
        identity = pair.identity
        verification = dict(verified=pair.verified, status=pair.verification)
        report = diagnose_kpair(pair, device=args.device)
    comparison = report.pop("score_comparison")
    result = json.dumps({"input": identity, "verification": verification,
                         "score_comparison": comparison, "diagnostics": report},
                        indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(result, file=stream)
    else:
        print(result)
    if comparison["status"] == "mismatch":
        raise SystemExit("frozen score mismatch: " + ", ".join(comparison["mismatches"]))


if __name__ == "__main__":
    main()
