# AlignHeb scale training on Cloud Run Jobs

This deploys but does **not execute** a single L4 job. The image contains code
and the Hebrew font archive, not caches, data pages, or model checkpoints.
Training reads a staged v3 cache and writes to local ephemeral storage; GCS
objects are uploaded through `google-cloud-storage` using the job service
account's Application Default Credentials.

## Prerequisites and IAM

Use an existing project, region with L4 Cloud Run Jobs capacity, Artifact
Registry Docker repository, GCS bucket(s), and service account. No resources
are provisioned here. The deployer needs Cloud Run job create/update,
permission to act as the service account, Artifact Registry write, and Docker
registry authentication. The runtime account needs `storage.objects.get` on
the input bucket and `storage.objects.get` and `storage.objects.create` on the
output bucket, plus `storage.objects.delete` for overwrites of `latest.json`
(e.g. Storage Object User scoped to the output bucket). The staging operator
needs upload permissions. Configure Cloud Run and Artifact Registry APIs and
quota separately. Runtime and input/output paths should be access-controlled.

## Export and stage

Export only training lines from the v3 cache; destination must not exist.
The exporter reads the source without changing it and streams strip bytes,
rewriting offsets. The source and destination must have enough disk space.
It excludes held-out line records and their ink bytes.

```bash
export ACCOUNT=GOOGLE_ACCOUNT PROJECT=PROJECT_ID
python alignheb/gcp-train/export_train_cache.py alignheb/.jepa/v3 /path/to/new-train-cache
gcloud storage cp --account="$ACCOUNT" --project="$PROJECT" --no-clobber \
  /path/to/new-train-cache/{cache.json,ink.f32} gs://BUCKET/inputs/CACHE_ID/
```

For a warm-started run, also stage the checkpoint:

```bash
gcloud storage cp --account="$ACCOUNT" --project="$PROJECT" --no-clobber \
  /path/to/jepa-731-25000.pt gs://BUCKET/inputs/WEIGHTS_ID/jepa-731-25000.pt
```

Use unique input paths and **never modify or replace** their objects. Stage the
same historical checkpoint for both arms when warm-starting; training starts each
arm with a fresh optimizer. For training from scratch, omit or leave
`WARM_START_URI` blank; the model starts with freshly initialized weights.
Use separate, unique output prefixes for each arm/seed/config.
Input object generations and the immutable run configuration are recorded in the
committed manifest and checked on retries. Do not write other data under a run
prefix. Do not start multiple executions of the same prefix: generation CAS
prevents conflicting commits but cannot prevent wasted duplicate GPU compute.

## Build and deploy

From the repository root, configure Docker's `gcloud` credential helper for
the registry hostname. The script pins the helper and deploy command to
`ACCOUNT` without changing the active gcloud account. Set required values explicitly
(no commas in values). With a tagged `IMAGE`, `deploy.sh`
builds and pushes for linux/amd64, then deploys by digest. With a digest-pinned
`IMAGE`, it skips building and pushing. The script does not execute the job.
It uses `gcloud beta run jobs deploy` because the six-hour GPU timeout requires
the long-running GPU Jobs preview.

```bash
export ACCOUNT=GOOGLE_ACCOUNT PROJECT=PROJECT_ID REGION=europe-west1 JOB=JOB_NAME
export SERVICE_ACCOUNT=JOB_SERVICE_ACCOUNT_EMAIL
export IMAGE=REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/alignheb:TAG
export CACHE_URI=gs://BUCKET/inputs/CACHE_ID
export WARM_START_URI= # Optional; set a gs:// checkpoint URI to warm-start.
export RUN_URI=gs://BUCKET/runs/UNIQUE_RUN_ID
export STEPS=25000 SEED=10731 SCALE_SIGMA=0.0 CHECKPOINT_EVERY=500
bash alignheb/gcp-train/deploy.sh
```

First use a separate canary prefix and job with `STEPS=2` and
`CHECKPOINT_EVERY=1`. Check the final manifest, then increase `STEPS` to 3 with
the same prefix and image digest and verify the logs start at step 3. Use new
prefixes for the experiment itself.

For the paired arm, deploy a distinct job with a distinct `RUN_URI`
and the same image digest, warm-start setting, cache, seed, steps and checkpoint interval,
changing `SCALE_SIGMA` to `0.125`. Use separate job names so
updating a job does not race a pending execution.
`SCALE_SIGMA` must be in [0, 1]; the paired experiment uses 0 and 0.125.
For a historical continuation, both arms use continuation seed 10731, not the
historical run's seed, so the old random stream is not replayed.
Verify L4 capacity and quota in the chosen region before deployment.

## Execute and monitor

Only after reviewing configuration, explicitly execute:

```bash
gcloud run jobs execute "$JOB" --account="$ACCOUNT" --project="$PROJECT" --region="$REGION"
gcloud run jobs executions list --job="$JOB" --account="$ACCOUNT" --project="$PROJECT" --region="$REGION"
gcloud run jobs logs read "$JOB" --account="$ACCOUNT" --project="$PROJECT" --region="$REGION" --limit=20
gcloud storage cat "$RUN_URI/latest.json" --account="$ACCOUNT" --project="$PROJECT"
```

Training logs loss and step at step 1, every 100 updates, and the final step.
The manifest's `step`, `target_steps`, and `completed` fields track the latest
recoverable progress and only advance after the checkpoint upload succeeds.

Inspect execution conditions and Cloud Logging for failures. The job has one
task, parallelism one, at most two retries, 4 CPUs, 16 GiB, and a six-hour
per-attempt timeout. It refuses CPU fallback. Local checkpoint writes are
followed by uploads to immutable unique commit paths, with `latest.json`
updated last using generation preconditions. An interrupted upload leaves
unreferenced objects; retry restores only the last committed resume checkpoint.
Concurrent writers based on the same generation cannot both commit. Do not
manually overwrite or delete the manifest while any execution is active.
The manifest identifies committed checkpoint generations; keep these objects
until the run and any retry are finished. Cleanup of orphaned commits is manual
and must happen only after all executions have stopped.

To extend a run once the old execution has stopped, redeploy with its same image
digest and settings and a higher `STEPS`, then explicitly execute. `latest.json`
retains the `exports` map from milestone steps to versioned checkpoint objects.
Milestones include 25,000, 30,000, 40,000, and 50,000 steps.
Download the weights from that map for downstream evaluation; `latest.pt`
contains the additional private optimizer and RNG state used for resuming.
