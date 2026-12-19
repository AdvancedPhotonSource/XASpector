# Third-party notices

XASpector's own code, its trained weights and its source data are released under the BSD licence in LICENSE.txt.
This repository contains no third-party source code or model weights except where stated below. The software and
models it uses are installed from their own distributions under their own licences; using XASpector with a potential
means accepting that potential's licence.

## Foundation potentials (installed, not included)

- **SevenNet-Omni** ("7net-omni"), through the `sevenn` package 0.13.0 (Kim et al.). The checkpoint is downloaded by
  `sevenn`; the paper's features came from the checkpoint with SHA-256
  `ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64`. Licence: see the SevenNet repository.
- **MACE-MPA-0** ("medium-mpa-0"), through `mace-torch` 0.3.16 (Batatia et al.). Licence: see the MACE repository and
  the model's release notes.
- **UMA-s 1.1** ("uma-s-1p1"), through `fairchem-core` 2.23.0 (Wood et al., Meta FAIR Chemistry). The weights are
  gated on Hugging Face under the FAIR Chemistry licence, which each user accepts there.

The released MLP weights (`weights/`) were trained on features from these potentials. The untrained MACE-MPA-0 states
in `weights/untrained/` are random initializations of MACE's architecture, drawn by MACE's own constructor (no
pretrained parameter), released so the paper's untrained control can be reproduced exactly.

## Comparison models (installed or fetched, not included)

- **AI-EXAFS** (Heras et al.): the from-scratch graph network uses AI-EXAFS's published architecture and
  configuration. Its code is fetched from its repository at a fixed commit by `pipeline/graph_network.py`, not
  included here.
- **XANESNET** wACSF descriptor (Gastegger et al.; Rankine and Penfold): `src/xaspector/descriptor.py` is an independent
  implementation of the published definition with XANESNET's default parameters; it contains no XANESNET code.
- **OmniXAS** (Kharel et al.): reproduced from its published description and released features; no OmniXAS code is
  included.

## Calculation codes (not included)

- **FEFF10** (Kas et al., University of Washington) computed the EXAFS labels. FEFF is licensed separately; the
  pipeline writes FEFF inputs with pymatgen and calls a FEFF10 build the user provides.
- **Larch** (Newville) reduced the measured EXAFS; installed in the `larch` environment.

## Structure images

The structure images in `paper/figures/renders/` were rendered by Pretty Crystal (X. Yin,
https://github.com/xyin-anl/pretty-crystal, commit f00d21d) from the released clusters; Pretty Crystal is not included
and is needed only to render a structure the figures do not already hold.

## Fonts

The figure scripts use the Lato typeface (Łukasz Dziedzic), licensed under the SIL Open Font License 1.1, installed
on the user's system; no font file is included.

## Bibliography style

None included.
