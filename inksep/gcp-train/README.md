# InkSep Stage 1 and Stage 2: Cloud Run L4

## Stage 1 ConvNeXt v3

```sh
inksep/gcp-train/train prepare stage1-v3-convnext --stage stage1 --steps 550
inksep/gcp-train/train submit stage1-v3-convnext
inksep/gcp-train/train monitor stage1-v3-convnext --watch --sync
inksep/gcp-train/train download stage1-v3-convnext --viewer
```

Stage 2 remains the default. Stage 1 uses ImageNet ConvNeXt-Tiny weights
pre-cached at image build time, with train/holdout texture splits. Stage 1
accepts `--seed`, `--lr`, `--min-lr`, `--warmup-steps`, `--val-every`,
`--snapshot-every`, `--page-loss-weight`, `--batch-size` and `--grad-accum`.
The same durable checkpoints, resume, live sync, and viewer download apply.
The shared job uses a four-hour timeout; Stage 1 throughput has not yet been
measured on this L4 setup. `submit` is the billable launch action.

## One-command workflow for v12 and later

From the repository root, after setting the local GCP environment (below):

```sh
inksep/gcp-train/train prepare v12-stage2-scratch --steps 1600 --description "v12: crossing-ink loss + ruled-line fixes"
inksep/gcp-train/train submit v12-stage2-scratch
inksep/gcp-train/train monitor v12-stage2-scratch --watch
inksep/gcp-train/train download v12-stage2-scratch --viewer
```

`prepare` creates a local, git-ignored `runspecs/<id>.json` and prints the
training preset; `submit` saves a copy to GCS and launches the job **asynchronously**.
`monitor` reads live GCS status and train/validation metrics (Ctrl-C stops
watching, not training). Add `--sync` to incrementally mirror status, metrics,
config and snapshots to `ink_sep/runs/<id>/` for live visual inspection in the
local viewer (it does **not** pull checkpoints). `download --viewer` syncs
those plus best/latest checkpoints, but avoids all 50-step immutable checkpoint
copies. `download --essential` pulls metadata, metrics and best/latest
checkpoints without snapshots; plain `download` pulls **everything**, including
all step checkpoints (several GB for a 1,600-step run). These downloads are
non-destructive and do not delete existing local files.

`train list` shows recent run IDs, `train logs <id> --follow` tails Cloud
Logging text output for the latest execution (or omit `--follow` for the
latest 100 lines), and `train cancel <id>
--yes` stops an active execution after explicit confirmation (without `--yes`
it prints which execution would be stopped). There is no SSH access.
To restart after interruption, use `train submit <id> --resume`: it refuses
concurrent executions of the same ID and uses the last durable checkpoint.
Do not change the run plan or image midway. `train --help` and each
subcommand's `--help` list the options.

The current image uses the **fixed v12 local-only from-scratch preset**:
384px, 2×4 effective batch 8, 4 workers, reflect padding, 0.6 full-page
probability, 0.5 rotation, texture split off, exotic train, Stage 1 probe,
seed 111, clDice 250/250, plus the crossing-ink/ruled-line fixes already
in `ink_sep/losses.py` and `document_synth/synth.py`. It is not an arbitrary training
image: `prepare` exposes the sweep knobs listed below. Changing code, assets or loss
settings requires a new image/deploy. Cloud Run Jobs have **no SSH access**
to a running machine; use `monitor`, Cloud Logging, and GCS artifacts instead.

### After v12: configurable sweeps (requires a new image deployment)

The next entrypoint schema supports `prepare --seed`, `--lr`, `--min-lr`,
`--warmup-steps`, `--cldice-start`, `--cldice-ramp`, `--val-every`,
`--snapshot-every`, `--full-page-prob`, `--rotation-prob`, `--init-weights`
and `--stage1-ckpt`. The two checkpoint options use a **bucket-relative**
`OTHER_RUN/checkpoints/best.pt` (or `latest.pt` / `step_NNNNNN.pt`), never a
local path or arbitrary GCS URI; mounted files are validated before training.
Warm-start initializes model weights only; resuming the same run uses its own
durable optimizer checkpoint and ignores `--init-weights`. `submit` refuses
non-default sweep options until `deploy.sh` installs an image with schema 2.
It checks any referenced GCS checkpoints before submitting a GPU job.
`--cldice-start 0 --cldice-ramp 0` enables full clDice immediately;
`--min-lr 0` is also valid.
**Do not deploy while v12 runs.**

Future deployments record image git SHA and entrypoint schema on the job;
`submit` copies the deployed image URI/SHA and local SHA to `submission.json`
and warns about image/code drift or uncommitted local training code. A
prebuilt `INKSEP_IMAGE` must be attested with `INKSEP_IMAGE_GIT_SHA`; normal
builds require committed image inputs. `train summary <id>` reports key
validation metrics and measured execution wall time; add `--hourly-usd RATE`
for an estimate using your own all-in L4/CPU/memory rate (no unverified
hard-coded cloud price). No deployment or run modification is required to
use `summary`.

The build context includes local CASIA trajectories, the Hebrew font archive,
source photographs, fonts, and a Stage 1 checkpoint. Review each dataset's
license and consent before pushing this image to any registry; the container
build check alone does not establish redistribution rights.

This is a **Cloud Run Job**, not a service or worker pool. Configure your
own project and bucket in the untracked `.env`; the default region is
`europe-west1`. One L4, 4 vCPU, 16 GiB, 4-hour task timeout, no automatic
retries. Costs accrue while the task runs; no GPU is reserved between executions.
The deployment uses `gcloud beta run jobs`: long-running GPU jobs require
the Beta launch-stage annotation. If a push succeeded but job creation failed,
rerun `deploy.sh` with `INKSEP_IMAGE=<pushed-image-uri>` to avoid a second push.

The job uses a **Cloud Storage FUSE volume** at `/mnt/inksep`, not Cloud Run's
RAM-backed writable filesystem. `ink_sep.train` writes its existing run layout
directly to `/mnt/inksep/runs/<run-id>/`. Closed files become GCS objects;
`status.json` and `metrics.jsonl` are updated periodically. Each validation
also writes a *new*, immutable `checkpoints/step_NNNNNN.pt` in addition to
`latest.pt`/`best.pt`. The next execution with the **same run ID** picks the
highest completed immutable step checkpoint, including optimizer state.
There is no separate asynchronous uploader: the FUSE volume performs the
upload on close, and adding a redundant push from the RAM-backed filesystem
would increase failure modes. Do not run two executions of the same ID
concurrently. GCS FUSE rename/append is not POSIX-atomic: monitor clients
should retry transient JSON/read errors, and immutable step checkpoints are
the authoritative resume source. Checkpoint intervals are 50 steps; a
termination can lose up to 49 steps. The resume stream is deterministic from
the checkpoint step but is not bit-exact relative to an uninterrupted stream.

## Prepare

Run from the repository root. Copy `.env.example` to `.env`, set
`INKSEP_GCP_PROJECT`, `INKSEP_GCP_ACCOUNT` and `INKSEP_GCP_BUCKET`, then
export them before using the Python `train` CLI:

```sh
set -a; source .env; set +a
```

The shell setup/deploy/execute/monitor scripts source `.env` automatically.
Requires Docker with `linux/amd64` buildx,
`gcloud` authenticated as your configured account, quota for a Cloud Run L4 in
`europe-west1`, and permission to create a bucket, repository and service
account. Review the assets before uploading private/contributor material:
the image includes the Hebrew font ZIP, CASIA WPTT trajectories, public
textures, exotic/math fonts, `0_p1.jpg`, in-the-wild validation images and
the single Stage 1 checkpoint. The `.dockerignore` excludes other runs.
Run `docker buildx build --platform linux/amd64 -f inksep/gcp-train/Dockerfile
-t inksep-local-test .` to inspect the build, or `deploy.sh` to build and push.
The original root `pyproject.toml` is not used in the image; container
dependencies are pinned in the Dockerfile.

```sh
bash inksep/gcp-train/setup.sh
bash inksep/gcp-train/deploy.sh
bash inksep/gcp-train/execute.sh smoke-20261211-a 2
bash inksep/gcp-train/execute.sh canary-20261211-a
```

Deploy does **not** launch billable compute. The optional second argument
overrides 400 steps for a short smoke run. Execution is synchronous with
`--wait`; run `monitor.sh canary-20261211-a` from another terminal. If the
job stops, execute with the **same ID** to resume. Job logs and task status
are also in the Cloud Run console. Download results:

```sh
gcloud storage cp --recursive "gs://${INKSEP_GCP_BUCKET}/runs/canary-20261211-a" ./ink_sep/runs/
```

Check `status.json` has `completed` and step `400`, and inspect `metrics.jsonl`,
`checkpoints/step_000400.pt` and snapshots. Compare median steady-state
`step_ms` after warmup, wall time including validation and input generation,
and GPU/CPU utilization. A 400-step canary validates plumbing and speed,
not final quality. These assets are fixed inside an immutable image, while
font selection now uses bundled fonts on all operating systems. That changes
the old macOS/Windows font distribution: compare future runs with the same
image and assets, not historical F1 numbers as an exact replication. The
bundled font catalog has no Georgian or CJK fonts, so those optional synthetic
script candidates are currently omitted.

Before a larger run, measure GCS FUSE checkpoint/metrics overhead and memory.
If frequent GCS FUSE appends are too slow, add a bounded async uploader with
explicit flush and failure propagation rather than silently buffering progress.

## Verified smoke run (2026-12-11)

`smoke-20261211-a` ran 2 steps on an NVIDIA L4 with CUDA 12.4. Cloud Run
execution `inksep-stage2-canary-rz9m2` succeeded in 3m24s, including a 1m34s
image import; the Python worker spent 161s on startup, probes, training,
validation, snapshots and GCS writes. Status finished `completed` at step 2.
The GCS volume contains metrics, snapshots and a 102.6 MB immutable
`checkpoints/step_000002.pt`; that object was downloaded and deserialized with
282 model tensors and 281 optimizer state items. Stage 1 probe metrics were
present. The first two recorded step averages were 27.4s and 14.0s, dominated
by data-loader warmup: **do not extrapolate canary throughput from this smoke**.
The 400-step canary has not yet run.

The first 400-step attempt, `canary-20261211-a`, failed at step 20 before
the first validation checkpoint: three decorative Rubik faces in the printed
Hebrew font pool caused Pillow's `OSError: array allocation size too large`
in a DataLoader worker. A Linux-container sweep also identified one affected
handwriting font. Those faces are now excluded from the respective pools;
the replacement canary should use a **new run ID** rather than append metrics
to this incomplete run.

The corrected 400-step run, `canary-20261211-b`, **completed** as Cloud Run
execution `inksep-stage2-canary-lwtgt` in 16m18s (including validation,
snapshots, GCS writes and startup). Median rolling step time over logged
steps 100–400 was **1.23s/step** on NVIDIA L4. The GCS run directory has
immutable checkpoints for every 50 steps through `step_000400.pt`, plus
`best.pt` and `latest.pt`. The final status is `completed`, step 400; final
`val_local_ink_f1=0.87431` and `wild_rot_iou=0.7817`. `train download
canary-20261211-b --essential` succeeded and the downloaded final checkpoint
loaded with model and optimizer state. This is a short infrastructure/perf
canary, **not a quality target or substitute for a 1,600-step v12 run**.
