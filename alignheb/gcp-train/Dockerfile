FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pillow==11.1.0 \
    scikit-image==0.25.2 fonttools==4.55.3 google-cloud-storage==2.19.0
WORKDIR /app
COPY alignheb/jepa_long_train.py alignheb/jepa_long_data.py alignheb/jepa_scale_augment.py \
    alignheb/jepa_scale_data.py alignheb/jepa_v3_train.py alignheb/jepa_v3.py \
    alignheb/jepa_v3_data.py alignheb/jepa_v2.py alignheb/jepa_v2_data.py \
    alignheb/jepa_v2_cache.py alignheb/control.py alignheb/fonts.py /app/alignheb/
COPY document_synth/__init__.py document_synth/synth.py document_synth/crossouts.py document_synth/overcrops.py document_synth/page3d.py document_synth/hebrew_words.txt document_synth/english_words.txt /app/document_synth/
COPY hebrew-fonts.zip /app/hebrew-fonts.zip
COPY alignheb/gcp-train/entrypoint.py /app/entrypoint.py
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "/app/entrypoint.py"]
