"""Per-atom features of a frozen foundation potential, with pretrained or untrained (randomly initialized) weights.

Each potential gives, for every atom, a set of named blocks: the scalar channels of each interaction layer and the
norms of its equivariant (l > 0) channels, so every block is invariant under rotation.

    SevenNet-Omni   sevenn 0.13.0, checkpoint "7net-omni", MPA head; the outputs of its equivariant gates
    MACE-MPA-0      mace-torch 0.3.16, "medium-mpa-0", float32; its node descriptors of every interaction
    UMA-s 1.1       fairchem-core 2.23.0, "uma-s-1p1", task "omat"; the output of every backbone block

Untrained weights are each architecture built from the potential's own configuration and initialized at a seed, with no
pretrained parameter loaded. The paper uses seeds 42, 43 and 44. SevenNet's and UMA's draws are reproduced from the
seed. MACE's constructor draws differently with the number of CPU threads, so the paper's three MACE draws are released
as files (weights/untrained/mace_seed<seed>.pt) and loaded with untrained_state=...

    blocks = load("sevennet", weights="pretrained", device="cpu")
    per_atom = blocks(structure)           # {block name: [atoms, channels] float32}

By default each package downloads its checkpoint. To use local files instead (an offline machine), set
XASPECTOR_SEVENNET_CHECKPOINT (checked against the paper's SHA-256), XASPECTOR_MACE_MODEL, and for UMA the Hugging Face cache
(HF_HUB_CACHE, with HF_HUB_OFFLINE=1).
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from typing import Callable

import numpy as np

POTENTIALS = {"sevennet": "SevenNet-Omni", "mace": "MACE-MPA-0", "uma": "UMA-s 1.1"}
SEVENNET_BLOCKS = ("h0s h0l1onorm h0l2enorm h0l3onorm h1s h1l1onorm h1l1enorm h1l2onorm h1l2enorm h1l3onorm "
                   "h1l3enorm h2l0onorm h2s h2l1onorm h2l1enorm h2l2onorm h2l2enorm h2l3onorm h2l3enorm h3s "
                   "h3l1onorm h3l2enorm h3l3onorm h4s").split()
SEVENNET_CHECKPOINT_SHA256 = "ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64"
MACE_MODEL = "medium-mpa-0"
UMA_MODEL = "uma-s-1p1"

Blocks = Callable[["object"], "OrderedDict[str, np.ndarray]"]


def load(potential: str, weights: str = "pretrained", seed: int = 42, device: str = "cpu",
         untrained_state=None) -> Blocks:
    """A function from a pymatgen Structure to its per-atom blocks. untrained_state: a saved MACE untrained state."""
    if weights not in ("pretrained", "untrained"):
        raise ValueError(f"weights must be 'pretrained' or 'untrained', not {weights!r}")
    untrained_seed = seed if weights == "untrained" else None
    if potential == "sevennet":
        return _sevennet(untrained_seed, device)
    if potential == "mace":
        return _mace(untrained_seed, device, untrained_state)
    if potential == "uma":
        return _uma(untrained_seed, device)
    raise ValueError(f"Unknown potential {potential!r}; choose one of {sorted(POTENTIALS)}")


def _atoms(structure):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(structure)


# --- SevenNet-Omni ---------------------------------------------------------------------------------------------------

def _irrep_norms(values: np.ndarray, irreps, prefix: str) -> "OrderedDict[str, np.ndarray]":
    """One gate output split into its even scalars (kept) and the norm of every other irrep's channels."""
    out: OrderedDict[str, list] = OrderedDict()
    cursor = 0
    for multiplicity, irrep in irreps:
        width = int(multiplicity) * int(irrep.dim)
        block = values[:, cursor:cursor + width].reshape(len(values), int(multiplicity), int(irrep.dim))
        cursor += width
        parity = {1: "e", -1: "o"}[int(irrep.p)]
        if int(irrep.l) == 0 and parity == "e":
            out.setdefault(f"{prefix}s", []).append(block[:, :, 0])
        else:
            out.setdefault(f"{prefix}l{int(irrep.l)}{parity}norm", []).append(np.linalg.norm(block, axis=2))
    if cursor != values.shape[1]:
        raise ValueError(f"irrep split consumed {cursor} of {values.shape[1]} columns")
    return OrderedDict((k, np.concatenate(v, axis=1).astype(np.float32)) for k, v in out.items())


def _sevennet(untrained_seed, device):
    import torch
    from e3nn.o3 import Irreps
    from sevenn import _keys as keys
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.calculator import SevenNetCalculator
    from sevenn.train.dataload import unlabeled_atoms_to_graph

    checkpoint = os.environ.get("XASPECTOR_SEVENNET_CHECKPOINT")
    if checkpoint:
        with open(checkpoint, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != SEVENNET_CHECKPOINT_SHA256:
            raise ValueError(f"{checkpoint} is not the SevenNet-Omni checkpoint the paper used (SHA-256 {sha})")
        calculator = SevenNetCalculator(model=checkpoint, file_type="checkpoint", modal="mpa", device=device)
    else:
        calculator = SevenNetCalculator(model="7net-omni", modal="mpa", device=device)
    if untrained_seed is not None:
        from sevenn import model_build
        config = calculator.sevennet_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(untrained_seed))
            model = model_build.build_E3_equivariant_model(config)
        model.set_is_batch_data(False)
        calculator = SevenNetCalculator(model=model, file_type="model_instance", modal="mpa", device=device,
                                        sevennet_config=config)
    model = calculator.model

    def blocks(structure):
        data = AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(_atoms(structure), calculator.cutoff,
                                                                      with_shift=False))
        if calculator.modal:
            data[keys.DATA_MODALITY] = calculator.modal
        data.to(calculator.device)
        out: OrderedDict[str, np.ndarray] = OrderedDict()
        with torch.no_grad():
            data = model._preprocess(data)
            gate = 0
            for name, module in model._modules.items():
                if name == "force_output":
                    break
                data = module(data)
                if name.endswith("_equivariant_gate"):
                    irreps = module.gate.irreps_out if hasattr(module, "gate") else Irreps(
                        model.get_irreps_in(name, "irreps_out"))
                    values = data[keys.NODE_FEATURE].detach().cpu().numpy().astype(np.float32)
                    out.update(_irrep_norms(values, irreps, f"h{gate}"))
                    gate += 1
        if tuple(out) != tuple(SEVENNET_BLOCKS):
            raise ValueError(f"Unexpected SevenNet block order {tuple(out)}")
        return out

    blocks.model = model
    return blocks


# --- MACE-MPA-0 ------------------------------------------------------------------------------------------------------

def _mace(untrained_seed, device, untrained_state=None):
    import torch
    from e3nn import o3
    from mace.calculators import mace_mp

    calculator = mace_mp(model=os.environ.get("XASPECTOR_MACE_MODEL", MACE_MODEL), device=device, default_dtype="float32")
    if untrained_seed is not None:
        from mace.tools import torch_tools
        from mace.tools.scripts_utils import extract_config_mace_model
        model = calculator.models[0]
        config = extract_config_mace_model(model)
        if "error" in config:
            raise ValueError(config["error"])
        config["atomic_numbers"] = model.atomic_numbers.detach().cpu().tolist()
        np.random.seed(int(untrained_seed))
        torch.manual_seed(int(untrained_seed))
        with torch_tools.default_dtype("float32"):
            rebuilt = type(model)(**config).to(device)
        if untrained_state is not None:  # the paper's draw (the constructor's draw depends on the thread count)
            rebuilt.load_state_dict(torch.load(untrained_state, map_location=device))
        for p in rebuilt.parameters():
            p.requires_grad_(False)
        calculator.models = [rebuilt.eval()]
    model = calculator.models[0]
    irreps = o3.Irreps(str(model.products[0].linear.irreps_out))
    layers = int(model.num_interactions)

    def blocks(structure):
        matrix = np.asarray(calculator.get_descriptors(_atoms(structure), invariants_only=False, num_layers=-1),
                            np.float32)
        out: OrderedDict[str, np.ndarray] = OrderedDict()
        invariant = int(irreps.dim) // int((irreps.lmax + 1) ** 2)
        cursor = 0
        for layer in range(layers):
            if layer == layers - 1:  # the last interaction keeps only invariant channels
                out[f"h{layer}s"] = matrix[:, cursor:cursor + invariant]
                cursor += invariant
                continue
            block, cursor, inner = matrix[:, cursor:cursor + int(irreps.dim)], cursor + int(irreps.dim), 0
            scalars, norms = [], OrderedDict()
            for multiplicity, irrep in irreps:
                width = int(multiplicity) * int(irrep.dim)
                part = block[:, inner:inner + width].reshape(len(matrix), int(multiplicity), int(irrep.dim))
                inner += width
                if int(irrep.l) == 0:
                    scalars.append(part[:, :, 0])
                else:
                    norms.setdefault(f"h{layer}l{int(irrep.l)}norm", []).append(np.linalg.norm(part, axis=2))
            if scalars:
                out[f"h{layer}s"] = np.concatenate(scalars, axis=1)
            for name, parts in norms.items():
                out[name] = np.concatenate(parts, axis=1)
        if cursor != matrix.shape[1]:
            raise ValueError(f"MACE descriptor split consumed {cursor} of {matrix.shape[1]} columns")
        return OrderedDict((k, v.astype(np.float32)) for k, v in out.items())

    blocks.model = model
    return blocks


# --- UMA-s 1.1 -------------------------------------------------------------------------------------------------------

def _uma(untrained_seed, device):
    """UMA's weights are gated on Hugging Face: accept its licence and log in (huggingface-cli login) first."""
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    if untrained_seed is None:
        unit = pretrained_mlip.get_predict_unit(UMA_MODEL, device=device)
    else:
        import fairchem.core.units.mlip_unit.utils as U
        from fairchem.core.units.mlip_unit.api.inference import inference_settings_default
        loader = U.load_state_dict

        def buffers_only(module, state_dict, strict=True):
            learned = {name for name, _ in module.named_parameters()}
            return loader(module, {k: v for k, v in state_dict.items() if k not in learned}, strict=False)
        # Unmerged experts: the merged fast path reloads the checkpoint at a new composition.
        settings = inference_settings_default()
        settings.merge_mole, settings.compile = False, False
        U.load_state_dict = buffers_only
        try:  # the predict unit seeds torch itself before building the model
            unit = pretrained_mlip.get_predict_unit(UMA_MODEL, inference_settings=settings, device=device,
                                                    seed=int(untrained_seed))
        finally:
            U.load_state_dict = loader
    model = unit.model.module if hasattr(unit.model, "module") else unit.model
    block_type = type(model.backbone.blocks[0])
    captured: dict[int, np.ndarray] = {}

    def hook(module, inputs, output):
        # The predict unit runs a per-composition copy of the blocks, so a global hook filtered by class is used.
        if isinstance(module, block_type):
            x = (output[0] if isinstance(output, tuple) else output).detach().float()
            side = int(round(x.shape[1] ** 0.5))
            parts = [x[:, 0, :]] + [x[:, l * l:(l + 1) * (l + 1), :].norm(dim=1) for l in range(1, side)]
            captured[len(captured)] = torch.cat(parts, dim=1).cpu().numpy()

    calculator = FAIRChemCalculator(unit, task_name="omat")

    def blocks(structure):
        captured.clear()
        atoms = _atoms(structure)
        atoms.calc = calculator
        handle = torch.nn.modules.module.register_module_forward_hook(hook)  # only while this structure is evaluated
        try:
            atoms.get_potential_energy()
        finally:
            handle.remove()
        if untrained_seed is not None and (unit.model.module if hasattr(unit.model, "module") else unit.model) is not model:
            raise RuntimeError("UMA reloaded its pretrained checkpoint during an untrained run")
        return OrderedDict((f"h{k}", captured[k].astype(np.float32)) for k in sorted(captured))

    blocks.model = model
    return blocks
