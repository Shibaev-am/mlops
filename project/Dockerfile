# Official NVIDIA wheel supplies the real Triton binaries and Python backend.
# This route is useful when the NGC container registry is unavailable.
FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5
LABEL org.opencontainers.image.base.name="python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5" \
      plotfinder.triton.distribution="nvidia-pytriton==0.7.0; Triton 2.51.0"
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-deps nvidia-pytriton==0.7.0 && \
    pip install --no-cache-dir numpy==1.26.4 faiss-cpu==1.10.0 packaging==24.2 && \
    cp /usr/local/lib/python3.11/site-packages/pytriton/tritonserver/python_backend_stubs/3.11/triton_python_backend_stub \
       /usr/local/lib/python3.11/site-packages/pytriton/tritonserver/backends/python/
COPY model_repository /models
COPY src/plotfinder /models/plot_search/1/plotfinder
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 LD_LIBRARY_PATH=/usr/local/lib
ENTRYPOINT ["/usr/local/lib/python3.11/site-packages/pytriton/tritonserver/bin/tritonserver"]
CMD ["--model-repository=/models", "--backend-directory=/usr/local/lib/python3.11/site-packages/pytriton/tritonserver/backends", "--strict-model-config=true"]
