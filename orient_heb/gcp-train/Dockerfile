FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    scipy==1.14.1 \
    pillow==11.1.0 \
    scikit-image==0.25.2 \
    timm==1.0.32 \
    safetensors==0.5.3
# Pre-cache ConvNeXtV2-Atto & ConvNeXtV2-Nano ImageNet weights so Cloud Run startup is instant and offline-safe
RUN python -c "import timm; timm.create_model('convnextv2_atto', pretrained=True, features_only=True); timm.create_model('convnextv2_nano', pretrained=True, features_only=True)"
WORKDIR /app
# Keep large static assets in cached layers when only Python changes.
COPY data /app/data
COPY hebrew-fonts.zip /app/
COPY ink_sep/in_the_wild/0_p1.jpg /app/ink_sep/in_the_wild/0_p1.jpg
COPY document_synth /app/document_synth
ARG SOURCE_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${SOURCE_GIT_SHA}"
COPY orient_heb/*.py /app/orient_heb/
COPY orient_heb/donated_orientations_2026_12.json /app/orient_heb/donated_orientations_2026_12.json
COPY orient_heb/gcp-train/entrypoint.py /app/entrypoint.py
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "/app/entrypoint.py"]
