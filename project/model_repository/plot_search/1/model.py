import os

import triton_python_backend_utils as pb_utils

from plotfinder.index import SearchIndex


class TritonPythonModel:
    def initialize(self, args):
        self.search_index = SearchIndex(os.environ.get("PLOTFINDER_ARTIFACTS", "/artifacts"))
        print("plot_search: loaded index once during initialize", flush=True)

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
                if tensor is None:
                    raise ValueError("Missing EMBEDDING")
                ids = self.search_index.search(tensor.as_numpy())
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[pb_utils.Tensor("NEIGHBOR_IDS", ids)]
                    )
                )
            except (ValueError, TypeError) as error:
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error))))
        return responses
