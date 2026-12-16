FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 \
    pillow==11.1.0 scikit-image==0.25.2
ENV TORCH_HOME=/opt/torch
RUN python -c "import torchvision; from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights; convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)"
WORKDIR /app
COPY data /app/data
COPY hebrew-fonts.zip 0_p1.jpg /app/
COPY document_synth /app/document_synth
COPY ink_sep/in_the_wild /app/ink_sep/in_the_wild
COPY ink_sep/runs/20261209_stage1_v1_ink_region_convnext/checkpoints/best.pt /app/ink_sep/runs/20261209_stage1_v1_ink_region_convnext/checkpoints/best.pt
# Keep large static inputs in cached layers when only Python changes.
ARG SOURCE_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${SOURCE_GIT_SHA}"
COPY ink_sep/*.py /app/ink_sep/
COPY inksep/gcp-train/entrypoint_config.py /app/entrypoint_config.py
COPY inksep/gcp-train/entrypoint.py /app/entrypoint.py
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 INKSEP_DURABLE_STEPS=1
ENTRYPOINT ["python", "/app/entrypoint.py"]
