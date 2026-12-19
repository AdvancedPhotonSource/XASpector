"""Compare the rebuilt numbers and tables with the manuscript.

    python paper/check.py        (after claims.py and tables.py)

Reads expected.csv (every quantitative claim of the main text and SI: where it is printed, the printed value, the
entry of numbers.json that rebuilds it, and how the rebuilt value is rounded for comparison), build/numbers.json and build/tables/rows.json, and writes
build/differences.md: every claim and table cell whose rebuilt value differs from the printed one, with both values,
then the claims that are not computed from the release data and why. Exits 1 if any claim could not be rebuilt;
differences are the result and do not change the exit status.

Rules in expected.csv:
    int                   a count, exact (a non-integral rebuilt value differs)
    num:N                 rounded to N decimals
    pct:N                 a fraction printed as a percentage, with its sign
    abspct:N              a decrease printed as its magnitude (the text says "lower"): a rebuilt value >= 0 differs
    magpct:N              a change printed as its magnitude, in either direction
    ci:N                  a contrast {point, low, high} as "point low high" in percent
    list:<rule>           several values, in order, each by <rule>
    le:<rule>, ge:<rule>  a bound printed in words ("at most", "at least", "never more than"): the rebuilt value, as
                          <rule> reads it (num, pct, abspct, magpct) and unrounded, must be <= or >= the printed one
    range:<rule>          the smallest and largest of a set of values (nested lists flattened), printed as "from to"
    true                  a statement; the rebuilt entry is {holds, detail}
    text                  an identifier
    row:<table>[:a-b]     a table row (cells a to b), keyed in expect as tables.py keys it
    figure, skip, none    not compared here (figures are rebuilt by paper/figures; none: not computable, see note)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("XASPECTOR_BUILD", HERE / "build"))


def fmt(rule, v):
    kind, _, d = rule.partition(":")
    if kind == "int":
        if v != int(v):
            return f"{v} (not a whole number)"
        return str(int(v))
    d = int(d)
    if kind == "abspct" and v >= 0:
        return f"{100 * v:+.{d}f} (an increase, printed as a decrease)"
    x = {"num": v, "pct": 100 * v, "abspct": 100 * abs(v), "magpct": 100 * abs(v)}[kind]
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def norm_expect(rule, e):
    kind, _, d = rule.partition(":")
    if kind == "int":
        return str(int(e))
    s = f"{float(e):.{int(d)}f}"
    return s.lstrip("-") if float(s) == 0 else s


def values(v):
    """The numbers of a rebuilt entry, in order, nested lists and dicts flattened."""
    if isinstance(v, dict):
        v = list(v.values())
    if not isinstance(v, list):
        return [v]
    return [x for item in v for x in values(item)]


def cells(line):
    return [c.strip() for c in line.strip().removesuffix("\\\\").strip().split("&")]


def clean(c):
    return " ".join(c.replace("$-$", "-").replace("\\%", "%").split())


def compare(row, numbers, tables):
    """(printed, rebuilt) when they differ, None when they agree."""
    rule, expect, key = row["rule"], row["expect"], row["key"]
    if rule.startswith("row:"):
        _, table, *span = rule.split(":")
        built = tables.get(table, {}).get(expect)
        if built is None:
            raise KeyError(f"no row {expect} in the rebuilt {table}")
        if span:
            a, b = map(int, span[0].split("-"))
            built = built[a:b + 1]
        printed = cells(row["printed"])
        diff = [(i, p, b) for i, (p, b) in enumerate(zip(printed, built)) if clean(p) != clean(b)]
        if len(printed) != len(built):
            diff.append((None, f"{len(printed)} cells", f"{len(built)} cells"))
        if not diff:
            return None
        return ("; ".join(f"cell {i}: {p}" for i, p, _ in diff), "; ".join(f"cell {i}: {b}" for i, _, b in diff))
    v = numbers[key]
    if rule == "true":
        return None if v["holds"] else (row["printed"], "does not hold: " + json.dumps(v["detail"], default=str)[:400])
    if rule == "text":
        return None if str(v) == expect else (expect, str(v))
    if rule.startswith("ci:"):
        sub = "pct:" + rule.split(":")[1]
        got = " ".join(fmt(sub, v[k]) for k in ("point", "low", "high"))
        want = " ".join(norm_expect(sub, e) for e in expect.split())
        return None if got == want else (want, got)
    if rule.startswith("list:"):
        sub = rule.removeprefix("list:")
        got = " ".join(fmt(sub, x) for x in values(v))
        want = " ".join(norm_expect(sub, e) for e in expect.split())
        return None if got == want else (want, got)
    if rule.startswith(("le:", "ge:")):
        op, sub = rule.split(":", 1)
        kind = sub.partition(":")[0]
        if kind == "abspct" and v >= 0:
            return f"{op} {expect}", fmt(sub, v)
        x = {"num": v, "pct": 100 * v, "abspct": 100 * abs(v), "magpct": 100 * abs(v)}[kind]
        ok = x <= float(expect) if op == "le" else x >= float(expect)
        return None if ok else (f"{op} {expect}", f"{x:.3f}")
    if rule.startswith("range:"):
        sub = rule.removeprefix("range:")
        xs = values(v)
        if sub.startswith(("abspct", "magpct")):
            wrong = [x for x in xs if sub.startswith("abspct") and x >= 0]
            if wrong:
                return expect, f"{len(wrong)} of {len(xs)} values are increases, printed as decreases: {wrong}"
            xs = [abs(x) for x in xs]
            sub = "pct:" + sub.split(":")[1]
        got = f"{fmt(sub, min(xs))} {fmt(sub, max(xs))}"
        want = " ".join(norm_expect(sub, e) for e in expect.split())
        return None if got == want else (want, got)
    got, want = fmt(rule, v), norm_expect(rule, expect)
    return None if got == want else (want, got)


def main():
    numbers = json.loads((BUILD / "numbers.json").read_text())
    rows_path = BUILD / "tables" / "rows.json"
    tables = json.loads(rows_path.read_text()) if rows_path.exists() else {}
    with (HERE / "expected.csv").open(newline="") as f:
        expected = list(csv.DictReader(f))
    differ, missing, unsourced, agree, skipped = [], [], [], 0, 0
    for row in expected:
        where = f"{row['file']}:{row['line']}"
        if row["rule"] in ("figure", "skip"):
            skipped += 1
            continue
        if row["rule"] == "none":
            unsourced.append(f"- {row['id']} ({where}), printed {row['printed']}: {row['note']}")
            continue
        if not row["rule"].startswith("row:") and row["key"] not in numbers:
            missing.append(f"- {row['id']} ({where}): no rebuilt value")
            continue
        try:
            d = compare(row, numbers, tables)
        except (KeyError, TypeError, ValueError) as e:
            missing.append(f"- {row['id']} ({where}): could not compare ({type(e).__name__}: {e})")
            continue
        if d is None:
            agree += 1
        else:
            cols = (row["id"], where, *d, row["note"])
            differ.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cols) + " |")
    out = ["# Rebuilt numbers against the manuscript", "",
           f"{agree} claims and table rows agree, {len(differ)} differ, {len(missing)} not rebuilt, "
           f"{len(unsourced)} not computable from the release data; {skipped} figure panels and rule lines are not "
           "compared here.", "", "## Differences", "", "| claim | where | printed | rebuilt | what |", "|---|---|---|---|---|",
           *differ, "", "## Not rebuilt", "", *(missing or ["none"]), "", "## Not computable from the release data", "",
           *(unsourced or ["none"]), ""]
    (BUILD / "differences.md").write_text("\n".join(out))
    print(f"{agree} agree, {len(differ)} differ, {len(missing)} not rebuilt, {len(unsourced)} not computable; "
          f"see {BUILD / 'differences.md'}")
    if missing:
        sys.exit(f"{len(missing)} claims could not be rebuilt")


if __name__ == "__main__":
    main()
