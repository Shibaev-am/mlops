"""Exercise the real Python backend entrypoint with Triton's thin tensor API substituted.

This does not claim to replace the Docker/network acceptance run.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_backend_survives_bad_request_and_loads_once(index_artifacts, monkeypatch):
    catalog, vectors = index_artifacts

    class Tensor:
        def __init__(self, name, values):
            self.name, self.values = name, values

        def as_numpy(self):
            return self.values

    api = SimpleNamespace(
        Tensor=Tensor,
        TritonError=ValueError,
        InferenceResponse=lambda **kwargs: kwargs,
        get_input_tensor_by_name=lambda request, name: request.get(name),
    )
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", api)
    monkeypatch.setenv("PLOTFINDER_ARTIFACTS", str(catalog.parent))
    path = Path(__file__).parents[1] / "model_repository" / "plot_search" / "1" / "model.py"
    spec = importlib.util.spec_from_file_location("triton_test_backend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TritonPythonModel()
    model.initialize({})
    cached_index = model.search_index
    requests = [
        {"EMBEDDING": Tensor("EMBEDDING", np.zeros(383, np.float32))},
        {"EMBEDDING": Tensor("EMBEDDING", vectors[0])},
    ]
    responses = model.execute(requests)
    assert isinstance(responses[0]["error"], ValueError)
    result = responses[1]["output_tensors"][0].as_numpy()
    assert result.dtype == np.int64 and result.shape == (5,) and result[0] == 3
    assert model.search_index is cached_index
