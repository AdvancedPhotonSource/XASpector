#!/usr/bin/env python3
"""Reduce the measured standards' scans to chi(k) with Larch, and decide which standards are eligible for EXAFS.

    pixi run -e larch python pipeline/measured/reduce_exafs.py [--measured data/measured] \
        [--feff data/measured/standards_feff] [--out data/measured/reduced]

Inputs: prepare.py's measured_raw_<El>.npz and structures_<El>.json; standards_feff.py's output for the known answer.

Per scan, sorted by energy with every point kept: E0 is the maximum of the first derivative within 20 eV of xraydb's
tabulated K edge. The usable window runs from E0 - 150 eV to the scan's end or 40 eV below the first K, L1, L2 or L3
edge of another element of the compound above E0, whichever comes first. A standard is eligible when its scan starts at
or below E0 - 150 eV, no such edge lies within [E0 - 150 eV, E0 + 12.5^2 / 0.2625 eV + 40 eV], and the usable window
reaches k = 12.5 per angstrom; otherwise the reason is recorded (insufficient reach, an interfering edge, a nonfinite
reduction, a zero-norm target). Reduction: Larch pre_edge (pre-edge line from -150 to -30 eV, quadratic normalization
from +150 eV to the usable end) and autobk (rbkg 1.0 angstrom, kweight 2, kmin 0, kmax the usable end in k at most 15,
Hanning window dk 0.1, nfft 2048, kstep 0.05, clamps 0 and 1 over 3 points); chi(k) interpolated linearly, without
extrapolation, onto k = 0.05 to 12.50 per angstrom. k = sqrt(0.2625 (E - E0)).

Known answer, before any measured scan: FEFF10's own mu(E) (xmu.dat) of the first computed site of each element's first
standard, reduced by the same autobk (edge step 1, E0 where xmu.dat's k column is zero) and divided by FEFF's atomic
background mu0, must match FEFF's chi.dat over k = 3 to 12: relative L2 of k^2 chi at most 0.15, unaligned and after a
best E0 shift. A failure stops the script.

Outputs (out/): reduced.npz (name <El>|<nn>, element, compound, mp_id, eligible, e0, k, chi), eligibility.json,
known_answer.json, parameters.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
ELEMENTS = ("Ti", "Fe", "Co", "Ni", "Cu")
ETOK = 0.2625  # eV per angstrom^-2 (Larch's own is 0.26246843)
E0_WINDOW, PRE, NORM1, K_REACH, EDGE_GAP, KMAX_CAP = 20.0, (-150.0, -30.0), 150.0, 12.5, 40.0, 15.0
K_OUT = np.round(0.05 * np.arange(1, 251), 10)  # 0.05 to 12.50
OTHER_EDGES = ("K", "L1", "L2", "L3")
PRE_EDGE = {"nnorm": 2, "nvict": 0, "npre": 1, "make_flat": True, "iscalc": False}
AUTOBK = {"rbkg": 1.0, "kweight": 2, "kmin": 0.0, "dk": 0.1, "win": "hanning", "nfft": 2048, "kstep": 0.05,
          "nclamp": 3, "clamp_lo": 0, "clamp_hi": 1, "calc_uncertainties": False}


def elements_of(structure):
    return sorted({sp["element"] for site in structure["sites"] for sp in site["species"]})


def find_e0(energy, mu, element):
    import xraydb
    edge = xraydb.xray_edge(element, "K").energy
    window = np.abs(energy - edge) <= E0_WINDOW
    return float(energy[window][np.argmax(np.gradient(mu, energy)[window])]), float(edge)


def window(energy, e0, absorber, others):
    """(usable end, ineligibility reason or None, the interfering edges found)."""
    import xraydb
    edges = sorted((float(e.energy), f"{el} {name}") for el in others if el != absorber
                   for name, e in [(n, xraydb.xray_edge(el, n)) for n in OTHER_EDGES] if e is not None)
    reach = e0 + K_REACH ** 2 / ETOK
    near = [(e, n) for e, n in edges if e0 + PRE[0] <= e <= reach + EDGE_GAP]
    end = min([energy[-1]] + [e - EDGE_GAP for e, _ in edges if e > e0])
    if near:
        return end, "an interfering edge", near
    if energy[0] > e0 + PRE[0] or end < reach:
        return end, "insufficient reach", near
    return end, None, near


def reduce_scan(energy, mu, e0, end):
    from larch import Group
    from larch.xafs import autobk, pre_edge
    group = Group()
    pre = {"e0": e0, "pre1": PRE[0], "pre2": PRE[1], "norm1": NORM1, "norm2": float(end - e0), **PRE_EDGE}
    pre_edge(energy, mu, group=group, **pre)
    bk = {"ek0": e0, "edge_step": float(group.edge_step), "kmax": float(min(np.sqrt(ETOK * (end - e0)), KMAX_CAP)), **AUTOBK}
    autobk(energy, mu, group=group, **bk)
    return np.interp(K_OUT, group.k, group.chi, left=np.nan, right=np.nan), {"pre_edge": pre, "autobk": bk}


def known_answer(elements, feff_root: Path):
    from larch import Group
    from larch.xafs import autobk
    from scipy.optimize import minimize_scalar
    with np.load(feff_root / "feff.npz", allow_pickle=False) as data:
        names = sorted(data["name"].astype(str))
    out = {}
    for el in elements:
        name = next(n for n in names if n.startswith(f"{el}|"))
        folder = feff_root / "sites" / el / name.split("|", 1)[1].replace("|", "_")
        x, ref = np.loadtxt(folder / "xmu.dat"), np.loadtxt(folder / "chi.dat")
        omega, kcol, mu, mu0 = x[:, 0], x[:, 2], x[:, 3], x[:, 4]
        e0 = float(omega[np.argmin(np.abs(kcol))])
        group = Group()
        autobk(omega, mu, group=group, ek0=e0, edge_step=1.0, kmax=float(min(kcol.max(), KMAX_CAP)), **AUTOBK)
        chi = np.interp(K_OUT, group.k, group.chi, left=np.nan, right=np.nan)
        background = np.interp(K_OUT, kcol, mu0)
        sel = (K_OUT >= 3.0) & (K_OUT <= 12.0)
        target = K_OUT[sel] ** 2 * np.interp(K_OUT[sel], ref[:, 0], ref[:, 1])

        def rel(c, shift=0.0):
            k_shift = np.sqrt(np.maximum(K_OUT[sel] ** 2 - ETOK * shift, 0.0))
            return float(np.linalg.norm(K_OUT[sel] ** 2 * np.interp(k_shift, K_OUT, c) - target) / np.linalg.norm(target))
        divided = chi / background
        best = minimize_scalar(lambda d: rel(divided, d), bounds=(-10.0, 10.0), method="bounded")
        row = {"site": name, "e0": e0, "relative_l2": rel(divided), "relative_l2_e0_shift": float(best.fun),
               "e0_shift_ev": float(best.x)}
        row["passed"] = bool(row["relative_l2"] <= 0.15 and row["relative_l2_e0_shift"] <= 0.15)
        out[el] = row
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measured", type=Path, default=DATA / "measured")
    p.add_argument("--feff", type=Path, default=DATA / "measured" / "standards_feff")
    p.add_argument("--out", type=Path, default=DATA / "measured" / "reduced")
    args = p.parse_args()
    import larch
    import xraydb
    args.out.mkdir(parents=True, exist_ok=True)
    known = known_answer(ELEMENTS, args.feff)
    (args.out / "known_answer.json").write_text(json.dumps(known, indent=1) + "\n")
    print(json.dumps(known), flush=True)
    if not all(r["passed"] for r in known.values()):
        raise SystemExit("The reduction does not reproduce FEFF's chi(k) from FEFF's mu(E)")
    rows, chis, counts = [], [], {}
    for el in ELEMENTS:
        entries = json.loads((args.measured / f"structures_{el}.json").read_text())
        with np.load(args.measured / f"measured_raw_{el}.npz", allow_pickle=False) as raw:
            compounds, offsets, energy_all, mu_all = raw["compound"].astype(str), raw["offsets"], raw["energy"], raw["absorbance"]
        if [e["compound"] for e in entries] != list(compounds):
            raise ValueError(f"{el}: scans and structures disagree in order")
        for i, entry in enumerate(entries):
            energy, mu = energy_all[offsets[i]:offsets[i + 1]], mu_all[offsets[i]:offsets[i + 1]]
            order = np.argsort(energy, kind="stable")
            energy, mu = np.asarray(energy[order], np.float64), np.asarray(mu[order], np.float64)
            e0, tabulated = find_e0(energy, mu, el)
            end, reason, near = window(energy, e0, el, elements_of(entry["structure"]))
            row = {"name": f"{el}|{i:02d}", "element": el, "compound": entry["compound"], "mp_id": entry["mp_id"],
                   "e0": e0, "tabulated_edge": tabulated, "scan": [float(energy[0]), float(energy[-1])],
                   "usable_end": float(end), "interfering_edges": near}
            chi = np.full(len(K_OUT), np.nan)
            if reason is None:
                chi, used = reduce_scan(energy, mu, e0, end)
                row["reduction"] = used
                y = K_OUT ** 2 * chi
                if not np.isfinite(chi).all():
                    reason = "a nonfinite reduction"
                elif not np.sum(y[(K_OUT >= 3.0) & (K_OUT <= 11.7 + 1e-9)] ** 2) > 0:
                    reason = "a zero-norm target"
            row["eligible"], row["reason"] = reason is None, reason
            rows.append(row)
            chis.append(chi)
        counts[el] = {"standards": len(entries), "eligible": sum(r["eligible"] for r in rows if r["element"] == el)}
    np.savez_compressed(args.out / "reduced.npz", name=np.asarray([r["name"] for r in rows]),
                        element=np.asarray([r["element"] for r in rows]), compound=np.asarray([r["compound"] for r in rows]),
                        mp_id=np.asarray([r["mp_id"] for r in rows]), eligible=np.asarray([r["eligible"] for r in rows]),
                        e0=np.asarray([r["e0"] for r in rows]), k=K_OUT, chi=np.asarray(chis))
    (args.out / "eligibility.json").write_text(json.dumps({"counts": counts, "standards": rows}, indent=1) + "\n")
    (args.out / "parameters.json").write_text(json.dumps({"larch": larch.__version__, "xraydb": xraydb.__version__,
                                                          "etok": ETOK, "pre_edge": PRE_EDGE, "autobk": AUTOBK}, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
