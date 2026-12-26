"""Cloud Run worker: local training with generation-guarded GCS commits."""
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

from google.api_core.exceptions import NotFound
from google.cloud import storage


def uri(value):
    if not value.startswith("gs://") or "/" not in value[5:]:
        raise ValueError(f"Expected gs://bucket/object: {value}")
    bucket, name = value[5:].split("/", 1)
    if not bucket or not name.strip("/"):
        raise ValueError(f"Expected nonempty bucket and object: {value}")
    return bucket, name.rstrip("/")


def blob_for(client, value):
    bucket, name = uri(value)
    return client.bucket(bucket).blob(name)


def read_version(blob):
    try:
        blob.reload()
    except NotFound:
        return None
    return int(blob.generation)


def download_pinned(blob, destination):
    generation = read_version(blob)
    if generation is None:
        raise FileNotFoundError(blob.name)
    blob.download_to_filename(str(destination), if_generation_match=generation)
    return generation


def run():
    import torch
    from alignheb.jepa_long_train import train
    from alignheb.jepa_v3_train import Windows

    env = os.environ
    steps, seed = int(env["STEPS"]), int(env["SEED"])
    sigma, every = float(env["SCALE_SIGMA"]), int(env["CHECKPOINT_EVERY"])
    if steps < 1 or every < 1 or not math.isfinite(sigma) or not 0 <= sigma <= 1:
        raise ValueError("Invalid training configuration")
    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("An NVIDIA L4 GPU is required")
    torch.set_num_threads(4)
    client = storage.Client()
    cache_uri, run_uri = (env[k].rstrip("/") for k in ("CACHE_URI", "RUN_URI"))
    warm_uri = env.get("WARM_START_URI", "").strip().rstrip("/")
    bucket_name, prefix = uri(run_uri)
    inputs = [cache_uri + "/cache.json"]
    if warm_uri:
        inputs.append(warm_uri)
    for value in inputs:
        input_bucket, input_name = uri(value)
        if input_bucket == bucket_name and input_name.startswith(prefix + "/"):
            raise ValueError("Input objects must be outside the run prefix")
    bucket = client.bucket(bucket_name)
    marker = bucket.blob(prefix + "/latest.json")
    marker_generation = read_version(marker)
    previous = None
    if marker_generation is not None:
        previous = json.loads(marker.download_as_bytes(if_generation_match=marker_generation))
    with tempfile.TemporaryDirectory(prefix="alignheb-") as tmp:
        root = Path(tmp)
        cache = root / "cache"
        cache.mkdir()
        cache_generations = {}
        for name in ("cache.json", "ink.f32"):
            cache_generations[name] = download_pinned(blob_for(client, cache_uri + "/" + name), cache / name)
        warm, warm_generation = None, None
        if warm_uri:
            warm = root / "warm.pt"
            warm_generation = download_pinned(blob_for(client, warm_uri), warm)
        plan = dict(image=env["TRAINER_IMAGE"], cache_uri=cache_uri, cache_generations=cache_generations,
                    warm_start_uri=warm_uri, warm_start_generation=warm_generation,
                    seed=seed, scale_sigma=sigma, checkpoint_every=every)
        if previous and previous["plan"] != plan:
            raise ValueError("Run prefix already belongs to a different immutable plan")
        if previous and previous["step"] >= steps:
            if previous["step"] > steps:
                raise ValueError("Committed checkpoint is beyond requested steps")
            print(f"Run already reached step {steps}", flush=True)
            return
        out, summaries = root / "output", root / "summaries"
        out.mkdir()
        summaries.mkdir()
        # The local resume file is restored from the last committed manifest, not
        # from partially uploaded checkpoint objects.
        if previous:
            obj = bucket.blob(previous["resume_object"])
            obj.download_to_filename(str(out / f"jepa-{seed}-latest.pt"),
                                     if_generation_match=previous["resume_generation"])
        exports = dict(previous["exports"]) if previous else {}
        execution_name = env.get("CLOUD_RUN_EXECUTION")

        def checkpoint(step, latest, milestone, summary):
            nonlocal marker_generation
            resume_file = Path(latest)
            if not resume_file.is_file():
                raise RuntimeError("Trainer did not write resume checkpoint before callback")
            token = uuid.uuid4().hex
            object_prefix = f"{prefix}/commits/{token}"
            if milestone is not None:
                path = Path(milestone)
                dest = bucket.blob(f"{object_prefix}/{path.name}")
                dest.upload_from_filename(str(path), if_generation_match=0)
                exports[str(step)] = {"object": dest.name, "generation": int(dest.generation)}
            summary_path = Path(summary)
            dest = bucket.blob(f"{object_prefix}/{summary_path.name}")
            dest.upload_from_filename(str(summary_path), if_generation_match=0)
            summary_object = {"object": dest.name, "generation": int(dest.generation)}
            dest = bucket.blob(f"{object_prefix}/latest.pt")
            dest.upload_from_filename(str(resume_file), if_generation_match=0)
            manifest = dict(plan=plan, resume_object=dest.name, resume_generation=int(dest.generation),
                            step=step, target_steps=steps, exports=exports, summary=summary_object,
                            execution=execution_name, completed=(step == steps))
            marker.upload_from_string(json.dumps(manifest), content_type="application/json",
                                      if_generation_match=marker_generation or 0)
            marker_generation = int(marker.generation)

        train(Windows("train", cache=cache), "jepa", steps=steps, seed=seed, device="cuda", output=out,
              summary_dir=summaries, scale_sigma=sigma, warm_start=warm,
              checkpoint_every=every, on_checkpoint=checkpoint)


if __name__ == "__main__":
    run()
