"""Table 1 and the Supplementary Tables as LaTeX, from build/numbers.json (run claims.py first).

    python paper/tables.py

Writes build/tables/<name>.tex, named as the manuscript's si_tables/ files (summary.tex is the body of the main text's
Table 1; worst.tex and refinement.tex are the tables written inline in the SI), and build/tables/rows.json: every body
row's cells as written, keyed by table and row, for check.py. The settings table lists settings, not results; it is
not rebuilt.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

BUILD = Path(os.environ.get("XASPECTOR_BUILD", Path(__file__).resolve().parent / "build"))
METALS = ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu")
POTENTIALS = {"sevennet": "SevenNet-Omni", "mace": "MACE-MPA-0", "uma": "UMA-s 1.1"}
LABELS = {"scratch": "From-scratch network", "scratch_paths": "From-scratch network + paths", "rdf": "RDF alone",
          "rdf_paths": "RDF + paths", "descriptor_rdf": "wACSFs + RDF", "descriptor_rdf_paths": "wACSFs + RDF + paths",
          "sevennet_broad_rdf": "SevenNet-Omni + broad RDF"}
for _p, _n in POTENTIALS.items():
    LABELS.update({_p: f"{_n}, features alone", f"{_p}_untrained42": f"{_n} untrained, features alone",
                   f"{_p}_rdf": f"{_n} + RDF", f"{_p}_rdf_paths": f"{_n} + RDF + paths",
                   f"{_p}_rdf_untrained42": f"{_n} untrained + RDF",
                   f"{_p}_rdf_paths_untrained42": f"{_n} untrained + RDF + paths"})
SPELLING = {"bromaide": "bromide", "chloraide": "chloride", "tetraihydrate": "tetrahydrate"}
ROWS: dict = {}


def num(x, d, plus=False):
    """A number as the manuscript prints it: $-$ for minus; no sign for zero; + for positive only if plus."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return s.lstrip("-")
    if s.startswith("-"):
        return "$-$" + s[1:]
    return "+" + s if plus else s


def ci(point, low, high, scale=100.0, plus=False):
    return f"{num(scale * point, 1, plus)} [{num(scale * low, 1, plus)}, {num(scale * high, 1, plus)}]"


def body(name, rows):
    """Body rows as LaTeX lines; rows are (key, cells) or a literal line (rules, spacing, group labels)."""
    ROWS[name] = {}
    out = []
    for r in rows:
        if isinstance(r, str):
            out.append(r)
            continue
        key, cells = r
        ROWS[name][key] = cells
        out.append(" & ".join(cells) + r" \\")
    return out


def write(name, head, rows, foot=(r"\bottomrule", r"\end{tabular}")):
    (BUILD / "tables" / f"{name}.tex").write_text("\n".join([*head, *body(name, rows), *foot]) + "\n")


def shaded(fraction):
    """A cell of Table 1: purple for a lower error, light red for a higher one, deepening to full at 30%."""
    p = float(f"{100 * fraction:.1f}")
    if p == 0:
        return "0.0"
    shade = min(100, int(abs(p) / 30 * 100 + 0.5))
    return f"\\cellcolor{{{'tbetter' if p < 0 else 'tworse'}!{shade}}}{num(p, 1, plus=True)}"


def summary(t):
    """Table 1 (main text): rows keyed '<features>|<other inputs>', untrained rows 'untrained <potential>|...'."""
    head = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r" & & \multicolumn{2}{c}{XANES} & \multicolumn{2}{c}{EXAFS} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"Site features & Other inputs & All & A tenth & All & A tenth \\", r"\midrule",
            r"\multicolumn{2}{l}{From-scratch network (reference)} & 0.0 & 0.0 & 0.0 & 0.0 \\", r"\midrule"]
    rows, last = [], None
    for key, cells in t.items():
        group, inputs = key.split("|")
        if group.startswith("untrained") and not (last or "").startswith("untrained"):
            rows += [r"\midrule", r"\multicolumn{6}{l}{\textit{Untrained potentials}} \\", r"\addlinespace[2pt]"]
        elif group in POTENTIALS.values() and last not in POTENTIALS.values():
            rows += [r"\midrule", r"\multicolumn{6}{l}{\textit{Pretrained potentials}} \\", r"\addlinespace[2pt]"]
        elif group != last and last is not None:
            rows.append(r"\addlinespace[2pt]")
        name = group.removeprefix("untrained ").replace("UMA-s 1.1", "UMA-s~1.1")
        rows.append((key, [name if group != last else "", inputs, *(shaded(v) for v in cells)]))
        last = group
    write("summary", head, rows)


def data(t):
    head = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Training} & \multicolumn{2}{c}{Validation} & \multicolumn{2}{c}{Test} & A tenth \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
            r"Metal & Sites & Materials & Sites & Materials & Sites & Materials & Sites \\", r"\midrule"]
    rows = [(m, [m, *(f"{v:,}" for v in t[m])]) for m in METALS]
    write("table4", head, rows + [r"\midrule", ("All", ["All", *(f"{v:,}" for v in t["All"])])])


def xanes_forms(t):
    head = [r"\begin{tabular}{lc}", r"\toprule", r"Path input & Relative XANES error (\%) \\", r"\midrule"]
    labels = {"ms85": r"Multiple scattering to 8.5~\AA", "ms6": r"Multiple scattering to 6~\AA{} (chosen)",
              "ss6": r"Single scattering to 9~\AA"}
    write("table_xanes_forms", head, [(k, [labels[k], ci(v["point"], v["low"], v["high"], plus=True)])
                                      for k, v in t.items()])


def finetune(t):
    head = [r"\begin{tabular}{llrllll}", r"\toprule",
            r"Potential & Training data & Sites & Whole potential & L2-SP & Best route & Best \\", r"\midrule"]
    rows = []
    for key, r in t.items():
        pot, size = key.split("|")
        rows.append((key, [pot, size, f"{r['sites']:,}", ci(*r["full"], scale=1), ci(*r["l2sp"], scale=1), r["best"],
                           ci(*r["best_value"], scale=1)]))
    write("table3", head, rows)


def per_metal(t):
    head = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule", r"Model & All & Ti & V & Cr & Mn & Fe & Co & Ni & Cu \\",
            r"\midrule"]
    rows = [r"\multicolumn{10}{l}{\textit{XANES}, mean error $\times 10^{3}$} \\", r"\addlinespace[2pt]"]
    rows += [(f"XANES|{LABELS[m]}", [LABELS[m], *(f"{1e3 * v[x]:.2f}" for x in ("All",) + METALS)])
             for m, v in t["XANES"].items()]
    rows += [r"\midrule", r"\multicolumn{10}{l}{\textit{EXAFS}, mean error } \\", r"\addlinespace[2pt]"]
    rows += [(f"EXAFS|{LABELS[m]}", [LABELS[m], *(f"{v[x]:.3f}" for x in ("All",) + METALS)])
             for m, v in t["EXAFS"].items()]
    write("table6-paths", head, rows)


def quartiles(t):
    head = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule", r" & All & Ti & V & Cr & Mn & Fe & Co & Ni & Cu \\",
            r"\midrule"]
    rows = []
    for region, scale, d, ours in (("XANES", 1e3, 2, "SevenNet-Omni + RDF"), ("EXAFS", 1, 3, "SevenNet-Omni + RDF + paths")):
        if rows:
            rows.append(r"\midrule")
        unit = r" $\times 10^{3}$" if scale != 1 else ""
        rows += [rf"\multicolumn{{10}}{{l}}{{\textit{{{region}}}, site error{unit}}} \\", r"\addlinespace[2pt]"]
        q = t[region]
        for model, label in (("scratch", "From-scratch network"), ("ours", ours)):
            rows.append(label + r" \\")
            for i, name in enumerate(("25th percentile", "Median", "75th percentile")):
                rows.append((f"{region}|{model}|{name}", [rf"\quad {name}",
                                                         *(f"{scale * q[x][model][i]:.{d}f}" for x in ("All",) + METALS)]))
        rows.append((f"{region}|change", [r"Change in mean error (\%)",
                                          *(f"${100 * q[x]['change']:.0f}$" for x in ("All",) + METALS)]))
    write("table8-paths", head, rows)


def damping(t):
    head = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
            r" & \multicolumn{4}{c}{Mean error} & \multicolumn{2}{c}{Relative error (\%)} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
            r"$\sigma^2$ (\AA$^2$) & From scratch & Broad RDF & Sharp RDF & Sharp RDF + paths & Sharp vs broad & "
            r"With paths vs from scratch \\", r"\midrule"]
    rows = []
    for s2, r in t.items():
        label = f"{float(s2):g}"
        rows.append((label, [label, *(f"{v:.3f}" for v in r["means"]), num(100 * r["vs_broad"], 1),
                             num(100 * r["vs_scratch"], 1)]))
    write("table2-paths", head, rows)


def by_k(t):
    head = [r"\begin{tabular}{lrrrrr}", r"\toprule", r" & & & \multicolumn{3}{c}{Features + RDF + paths} \\",
            r"\cmidrule(lr){4-6}",
            r"$k$ (\AA$^{-1}$) & From-scratch network & RDF + paths & SevenNet-Omni & MACE-MPA-0 & UMA-s 1.1 \\",
            r"\midrule"]
    rows = []
    for b, v in t.items():
        label = f"{int(b)}--{int(b) + 1}"
        rows.append((label, [label, *(f"{x:.3f}" for x in v)]))
    write("table9-paths", head, rows)


def vs_rdf(t):
    head = [r"\begin{tabular}{llllll}", r"\toprule",
            r" & & \multicolumn{2}{c}{XANES} & \multicolumn{2}{c}{EXAFS} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"Potential & Weights & All data & A tenth & All data & A tenth \\", r"\midrule"]
    rows = []
    for i, p in enumerate(POTENTIALS):
        if i:
            rows.append(r"\addlinespace")
        for key, cells in t.items():
            pot, weights = key.split("|")
            if pot == p:
                rows.append((f"{POTENTIALS[p]}|{weights}", [POTENTIALS[p] if weights == "pretrained" else "", weights,
                                                            *("---" if c is None else ci(c["point"], c["low"], c["high"])
                                                              for c in cells)]))
    write("table1-paths", head, rows)


def compound(name):
    """Standard names as printed: spelling fixed, digits of formula tokens subscripted."""
    for wrong, right in SPELLING.items():
        name = name.replace(wrong, right)
    sub = lambda t: re.sub(r"(?<=[A-Za-z)])(\d+(?:\.\d+)?)", r"$_{\1}$", t)  # noqa: E731
    return " ".join(sub(w) if re.fullmatch(r"[A-Z][A-Za-z0-9().]*\d[A-Za-z0-9().]*", w) else w for w in name.split(" "))


def standards(t):
    cols = (r"Element & Standard & Structure & In test & Predicted & \shortstack{Measured\\mean} & Predicted & FEFF & "
            r"\shortstack{Measured\\mean} \\")
    head = [r"\begin{longtable}{lllcrrrrr}",
            r"\caption{\textbf{The 63 measured standards.} Error $\varepsilon$ of each prediction after calibration to "
            r"the measured spectrum with parameters fitted on the same element's other standards. Predicted: pretrained "
            r"SevenNet-Omni features with the RDF and, for EXAFS, the paths. In test: the material is in the released "
            r"test set. Measured mean: the mean of the element's other standards.}\label{tab:standards}\\",
            r"\toprule", r" & & & & \multicolumn{2}{c}{XANES} & \multicolumn{3}{c}{EXAFS} \\",
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}", cols, r"\midrule", r"\endfirsthead", r"\toprule", cols, r"\midrule",
            r"\endhead", r"\bottomrule", r"\endlastfoot"]
    rows, seen = [], {}
    for r in t:
        seen[r["mp_id"]] = seen.get(r["mp_id"], 0) + 1
        key = r["mp_id"] if seen[r["mp_id"]] == 1 else f"{r['mp_id']}#{seen[r['mp_id']]}"
        rows.append((key, [r["element"], compound(r["compound"]), r["mp_id"], "yes" if r["in_test"] else "",
                           *(f"{v:.3f}" for v in r["values"])]))
    write("table7-paths", head, rows, foot=(r"\end{longtable}",))


def worst(t):
    head = [r"\begin{tabular}{lccc}", r"\hline",
            r"Training materials with the same elements & Test sites & Worst EXAFS tenth & Worst XANES tenth \\", r"\hline"]
    cells = lambda k: (k, [k, f"{t[k][0]:,}", f"{100 * t[k][1]:.0f}\\%", f"{100 * t[k][2]:.0f}\\%"])  # noqa: E731
    rows = [cells(k) for k in t if k != "All"] + [r"\hline", cells("All")]
    write("worst", head, rows, foot=(r"\hline", r"\end{tabular}"))


def refinement(t):
    head = [r"\begin{tabular}{lccccccc}", r"\hline",
            r" & \multicolumn{3}{c}{Median error (percentage points)} & \multicolumn{2}{c}{XANES change} & "
            r"\multicolumn{2}{c}{EXAFS change} \\",
            r"Distortion & XANES, shift fitted & XANES, no shift & EXAFS & cosine & size ratio & cosine & size ratio \\",
            r"\hline"]
    rows = [(k, [k, *(f"{v:.2f}" for v in r["errors"] + r["forward"])]) for k, r in t.items()]
    write("refinement", head, rows, foot=(r"\hline", r"\end{tabular}"))


def main():
    tables = json.loads((BUILD / "numbers.json").read_text())["tables"]
    (BUILD / "tables").mkdir(parents=True, exist_ok=True)
    for name, make in (("summary", summary), ("data", data), ("xanes_forms", xanes_forms), ("finetune", finetune),
                       ("per_metal", per_metal), ("quartiles", quartiles), ("damping", damping), ("by_k", by_k),
                       ("vs_rdf", vs_rdf), ("standards", standards), ("worst", worst), ("refinement", refinement)):
        make(tables[name])
    (BUILD / "tables" / "rows.json").write_text(json.dumps(ROWS, indent=1) + "\n")


if __name__ == "__main__":
    main()
