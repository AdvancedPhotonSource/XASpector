"""Build every figure of the paper and the Supplement from the released source data, into paper/build/figures/.

    XASPECTOR_DATA=<data folder> python paper/figures/make_all.py            (all figures)
    XASPECTOR_DATA=<data folder> python paper/figures/make_all.py fig2 figS1  (some)

Each figure writes <name>.pdf, named by its number in the paper (fig1 to fig6, figS1), a PNG to look at and <name>.numbers.json, the numbers
it plots. A figure that fails is reported and the others still build; the command then exits with an error.
"""
import importlib
from pathlib import Path
import sys
import traceback

sys.path[:0] = [str(Path(__file__).resolve().parent)]  # the figure modules import each other by name

FIGURES = ["fig1_paths", "fig2_predictions", "fig3_exafs", "fig4_pretraining", "fig5_refinement", "fig6_measured",
           "figS1_exafs_examples"]


def main(names):
    chosen = [f for f in FIGURES if not names or any(f.split("_")[0] == n or f == n for n in names)]
    failed = []
    for name in chosen:
        try:
            importlib.import_module(name).main()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        sys.exit(f"figures that failed: {', '.join(failed)}")


if __name__ == "__main__":
    main(sys.argv[1:])
