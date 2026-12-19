"""The from-scratch network's deeper versions are AI-EXAFS's network plus layers after its pooling.

Failure caught: pipeline/graph_network.pooled, a copy of ExafsGNN.forward up to its pooling, drifting from AI-EXAFS's
own forward pass (another AI-EXAFS commit, or a layer left out), so that the deeper versions and the version with the
paths would not be the published network with layers added. Checked on a small random graph batch on the CPU: the
published network's output must equal its output layer applied to pooled(); the deeper versions must give spectra of
the network's size.

Runs in the `graph` environment (torch_geometric and AI-EXAFS's dependencies); AI-EXAFS's code is fetched as
pipeline/graph_network.py fetches it (or read from XASPECTOR_AIEXAFS). Skipped elsewhere.
"""
import importlib.util
from pathlib import Path
import sys

import pytest

if any(importlib.util.find_spec(m) is None for m in ("torch_geometric", "lightning")):
    pytest.skip("the graph environment is not installed", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import graph_network as G  # noqa: E402


def test_deeper_versions_extend_the_published_network(tmp_path):
    import torch
    from torch_geometric.data import Batch, Data
    G.unpack(tmp_path)
    from ai_exafs.models.gnn import ExafsGNN
    torch.manual_seed(0)
    graphs = []
    for n in (5, 9):
        edges = torch.tensor([[i, j] for i in range(n) for j in range(n) if i != j]).T
        graphs.append(Data(x=torch.rand(n, G.CONFIG["in_features"]), edge_index=edges,
                           edge_attr=torch.rand(edges.shape[1], 1)))
    batch = Batch.from_data_list(graphs)
    batch.paths = torch.rand(2, 720)
    published = ExafsGNN(**G.CONFIG).eval()
    with torch.no_grad():
        direct = published(batch)
        rebuilt = torch.sigmoid(published.gnn.lin_b(G.pooled(published.gnn, batch)))
    assert torch.allclose(direct, rebuilt, atol=1e-6), float((direct - rebuilt).abs().max())
    Deeper = G.deeper_gnn()
    for extra in ({"extra_layers": 1}, {"extra_layers": 2}, {"extra_layers": 1, "path_features": 720}):
        with torch.no_grad():
            out = Deeper(**extra, **G.CONFIG).eval()(batch)
        assert out.shape == direct.shape and torch.isfinite(out).all(), extra
