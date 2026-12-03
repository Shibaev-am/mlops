"""The only online search path used by the CLI and demo."""

import numpy as np
import tritonclient.http as http


class SearchClient:
    def __init__(self, url="localhost:8000", model="plot_search"):
        self.client = http.InferenceServerClient(
            url=url, connection_timeout=30, network_timeout=120
        )
        self.model = model

    def search(self, embedding):
        embedding = np.asarray(embedding)
        tensor = http.InferInput("EMBEDDING", embedding.shape, "FP32")
        tensor.set_data_from_numpy(embedding)
        result = self.client.infer(
            self.model, [tensor], outputs=[http.InferRequestedOutput("NEIGHBOR_IDS")]
        )
        ids = result.as_numpy("NEIGHBOR_IDS")
        if ids is None or ids.shape != (5,) or ids.dtype != np.int64:
            raise ValueError("Invalid server response; expected INT64[5]")
        return ids

    def ready(self):
        return self.client.is_server_ready() and self.client.is_model_ready(self.model)
