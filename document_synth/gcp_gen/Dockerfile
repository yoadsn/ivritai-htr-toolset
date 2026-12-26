FROM python:3.12-slim

RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    scipy==1.14.1 \
    pillow==11.1.0 \
    scikit-image==0.25.2 \
    fonttools==4.55.3 \
    google-cloud-storage==2.19.0

WORKDIR /app

# Keep large static assets in cached layers when only Python changes.
COPY hebrew-fonts.zip /app/hebrew-fonts.zip
COPY document_synth/textures /app/document_synth/textures
COPY document_synth/fonts /app/document_synth/fonts
COPY document_synth/hebrew_words.txt /app/document_synth/hebrew_words.txt
COPY document_synth/english_words.txt /app/document_synth/english_words.txt

ARG SOURCE_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${SOURCE_GIT_SHA}"

COPY document_synth/*.py /app/document_synth/
COPY document_synth/gcp_gen/*.py /app/document_synth/gcp_gen/

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

ENTRYPOINT ["python", "-m", "document_synth.gcp_gen.entrypoint"]
