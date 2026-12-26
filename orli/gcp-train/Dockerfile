FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    scipy==1.14.1 \
    pillow==11.1.0 \
    scikit-image==0.25.2 \
    timm==1.0.32 \
    safetensors==0.5.3
WORKDIR /app
# Keep large static assets in cached layers when only Python changes.
COPY data /app/data
COPY hebrew-fonts.zip /app/
COPY ink_sep/in_the_wild/0_p1.jpg \
     ink_sep/in_the_wild/01_332e3642_2_p1.jpg \
     ink_sep/in_the_wild/06_13f89fff_0_p7.jpg \
     ink_sep/in_the_wild/04_8aab8bd3_3_p1.jpg \
     /app/ink_sep/in_the_wild/
COPY document_synth /app/document_synth
ARG SOURCE_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${SOURCE_GIT_SHA}"
COPY orli_ft/*.py /app/orli_ft/
COPY orli_ft/core /app/orli_ft/core
COPY orli/gcp-train/entrypoint_config.py /app/entrypoint_config.py
COPY orli/gcp-train/entrypoint.py /app/entrypoint.py
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ORLI_DURABLE_STEPS=1
ENTRYPOINT ["python", "/app/entrypoint.py"]
