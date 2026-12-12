"""SageMakerTrainingDispatcher — the deferred AWS cloud TrainingDispatcher
provider (D-01b fast-follow), mirroring ModalTrainingDispatcher's structure
exactly: AWS SageMaker training-job APIs in place of Modal spawn/FunctionCall,
S3 in place of a Modal Volume.

`boto3` is imported lazily inside each method — never at module import time —
so this module (and everything that imports it, e.g. routers/training.py)
loads cleanly even where boto3/AWS credentials are absent. Tests exercise
this module by injecting a fake `boto3` module via monkeypatch on
sys.modules, with no real AWS account or network call required (mirroring
dispatcher_modal.py's fake `modal` module test pattern). No new dependency:
boto3==1.43.46 is already pinned in deploy/requirements-backend.txt.

The SageMaker training IMAGE/entrypoint (the container that runs the
SFT->DPO->RL pipeline, referenced below via TWIN_SAGEMAKER_IMAGE_URI) is a
separate deploy artifact analogous to modal_app.py's pre-deployed
train_pipeline function — out of scope for this dispatcher, which only
submits/polls/fetches/syncs jobs against an already-published image.

Errors are wrapped with fix-it context, mirroring
ModalTrainingDispatcher/TwinAdapterServer.invoke's informative-RuntimeError
style, rather than letting a bare boto3 exception or KeyError surface to the
caller. Missing required config never leaks its (absent) value, only the
name of the missing env var.

Env-var config namespace (TWIN_SAGEMAKER_*):
  TWIN_SAGEMAKER_ROLE_ARN         required — SageMaker execution role ARN.
  TWIN_SAGEMAKER_IMAGE_URI        required — the pre-deployed training image URI.
  TWIN_SAGEMAKER_S3_OUTPUT_PATH   an explicit s3:// output location; if unset,
                                  derived from TWIN_SAGEMAKER_S3_BUCKET.
  TWIN_SAGEMAKER_S3_BUCKET        fallback bucket name used to derive an
                                  s3:// output path when S3_OUTPUT_PATH is unset.
  TWIN_SAGEMAKER_INSTANCE_TYPE    default "ml.g5.xlarge" (matches this
                                  account's approved Service Quotas increase
                                  L-B6D80D9C for ml.g5.xlarge training-job
                                  usage in us-east-2).
  TWIN_SAGEMAKER_REGION           default "us-east-2".
"""

from __future__ import annotations

import os

from training.dispatcher import TrainingDispatcher

_JOB_NAME_PREFIX = "twin-train"
_MAX_JOB_NAME_LEN = 63  # SageMaker's TrainingJobName length limit
_DEFAULT_INSTANCE_TYPE = "ml.g5.xlarge"
_DEFAULT_REGION = "us-east-2"
_DEFAULT_VOLUME_SIZE_GB = 100
_DEFAULT_MAX_RUNTIME_S = 24 * 60 * 60  # 24h

# SageMaker TrainingJobStatus -> this project's poll() vocabulary
# ("running" | "done" | "failed" | "expired"). "Stopping" is an in-flight
# transitional state, so it maps to "running" (not yet terminal).
_STATUS_MAP = {
    "InProgress": "running",
    "Stopping": "running",
    "Completed": "done",
    "Failed": "failed",
    "Stopped": "failed",
}


class SageMakerTrainingDispatcher(TrainingDispatcher):
    def dispatch(self, dev_id: str, config: dict) -> str:
        import boto3

        role_arn = os.environ.get("TWIN_SAGEMAKER_ROLE_ARN")
        if not role_arn:
            raise self._missing_config_error("TWIN_SAGEMAKER_ROLE_ARN", "the SageMaker execution role ARN")
        image_uri = os.environ.get("TWIN_SAGEMAKER_IMAGE_URI")
        if not image_uri:
            raise self._missing_config_error("TWIN_SAGEMAKER_IMAGE_URI", "the pre-deployed training image URI")
        output_path = self._resolve_s3_output_path()
        if not output_path:
            raise self._missing_config_error(
                "TWIN_SAGEMAKER_S3_OUTPUT_PATH (or TWIN_SAGEMAKER_S3_BUCKET)",
                "an S3 location for training output",
            )

        region = os.environ.get("TWIN_SAGEMAKER_REGION", _DEFAULT_REGION)
        instance_type = os.environ.get("TWIN_SAGEMAKER_INSTANCE_TYPE", _DEFAULT_INSTANCE_TYPE)
        job_name = self._make_job_name(dev_id)

        try:
            client = boto3.client("sagemaker", region_name=region)
            # create_training_job is SageMaker's non-blocking submit call --
            # it returns as soon as the job is ACCEPTED, never waiting for
            # training to run (TRN-01's "never blocks the request"
            # requirement). Never call a waiter or describe_training_job here.
            client.create_training_job(
                TrainingJobName=job_name,
                AlgorithmSpecification={"TrainingImage": image_uri, "TrainingInputMode": "File"},
                RoleArn=role_arn,
                OutputDataConfig={"S3OutputPath": output_path},
                ResourceConfig={
                    "InstanceType": instance_type,
                    "InstanceCount": 1,
                    "VolumeSizeInGB": _DEFAULT_VOLUME_SIZE_GB,
                },
                StoppingCondition={"MaxRuntimeInSeconds": _DEFAULT_MAX_RUNTIME_S},
                HyperParameters={"dev_id": dev_id, "version": str(config.get("version", 1))},
            )
        except Exception as exc:
            raise RuntimeError(
                f"SageMakerTrainingDispatcher.dispatch: create_training_job failed for "
                f"dev_id {dev_id!r} ({exc!r}). Check TWIN_SAGEMAKER_ROLE_ARN's permissions "
                f"and TWIN_SAGEMAKER_IMAGE_URI's validity — the training image/entrypoint "
                f"itself (the container that runs the SFT->DPO->RL pipeline) is a separate "
                f"deploy artifact, analogous to modal_app.py, not managed by this dispatcher."
            ) from exc
        return job_name

    def poll(self, job_id: str) -> str:
        import boto3

        region = os.environ.get("TWIN_SAGEMAKER_REGION", _DEFAULT_REGION)
        client = boto3.client("sagemaker", region_name=region)
        try:
            # A single describe_training_job call — an immediate/zero-timeout
            # status check, never a waiter (non-blocking, TRN-01).
            resp = client.describe_training_job(TrainingJobName=job_id)
        except Exception as exc:
            raise RuntimeError(
                f"SageMakerTrainingDispatcher.poll: could not describe training job "
                f"{job_id!r} ({exc!r}). job_id must be the TrainingJobName returned by "
                f"a prior dispatch() call, not a hand-constructed identifier."
            ) from exc
        status = resp.get("TrainingJobStatus", "InProgress")
        return _STATUS_MAP.get(status, "running")

    def fetch_result(self, job_id: str) -> dict:
        import boto3

        region = os.environ.get("TWIN_SAGEMAKER_REGION", _DEFAULT_REGION)
        client = boto3.client("sagemaker", region_name=region)
        try:
            resp = client.describe_training_job(TrainingJobName=job_id)
        except Exception as exc:
            raise RuntimeError(
                f"SageMakerTrainingDispatcher.fetch_result: could not fetch the result "
                f"for job_id {job_id!r} ({exc!r}). Call poll(job_id) first and only "
                f"fetch_result once it reports \"done\" — calling this while still "
                f"\"running\" or after \"failed\" will fail."
            ) from exc

        hyperparams = resp.get("HyperParameters", {}) or {}
        model_artifacts = resp.get("ModelArtifacts", {}) or {}
        output_config = resp.get("OutputDataConfig", {}) or {}
        adapter_path = model_artifacts.get("S3ModelArtifacts") or output_config.get("S3OutputPath")

        try:
            version = int(hyperparams.get("version", 1))
        except (TypeError, ValueError):
            version = 1

        metrics = {}
        for entry in resp.get("FinalMetricDataList") or []:
            name = entry.get("MetricName")
            if name:
                metrics[name] = entry.get("Value")

        result = {"adapter_path": adapter_path, "version": version, "metrics": metrics}
        if "stage" in hyperparams:
            result["stage"] = hyperparams["stage"]
        return result

    def sync_adapter_files(self, remote_path: str, local_dir: str) -> str:
        """Download a trained adapter's files from S3 (remote_path, the
        `adapter_path` fetch_result() returns) into local_dir on this
        machine, returning local_dir.

        Not part of the TrainingDispatcher ABC (dispatch/poll/fetch_result
        only) because the download mechanism is inherently
        provider-specific (ModalTrainingDispatcher pulls from a Modal
        Volume; this pulls from S3) — this project's must_haves key_link
        chain ("job done -> fetch_result -> adapter files ->
        register_adapter_version -> register_adapter") needs an explicit
        sync-back step: fetch_result alone only returns the REMOTE S3 path +
        metrics; the adapter's actual weight files still live in S3 until
        this step pulls them onto the local filesystem that
        TwinAdapterServer.register_adapter (a local PeftModel.load_adapter
        call) can read. Callers reach this through a concrete
        SageMakerTrainingDispatcher instance, never by importing boto3
        themselves.

        Uses a single list_objects_v2 call (acceptable for the MVP's
        expected adapter-file counts); a paginator could be added later for
        buckets with more than 1000 objects under the prefix.
        """
        import boto3

        bucket, prefix = self._parse_s3_uri(remote_path)
        region = os.environ.get("TWIN_SAGEMAKER_REGION", _DEFAULT_REGION)
        client = boto3.client("s3", region_name=region)
        os.makedirs(local_dir, exist_ok=True)

        resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        for obj in resp.get("Contents") or []:
            key = obj["Key"]
            if key.endswith("/"):
                continue  # a directory marker, not a real object
            rel = os.path.relpath(key, prefix)
            dest = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dest) or local_dir, exist_ok=True)
            client.download_file(bucket, key, dest)
        return local_dir

    # --- internals -------------------------------------------------------

    @staticmethod
    def _missing_config_error(env_var: str, what: str) -> RuntimeError:
        return RuntimeError(
            f"SageMakerTrainingDispatcher.dispatch: missing required env var {env_var} "
            f"({what}). A role ARN, a training image URI, and an S3 output path are all "
            f"required to submit a SageMaker training job — the SageMaker training image "
            f"itself (the container that runs the SFT->DPO->RL pipeline) is a separate "
            f"deploy artifact, analogous to modal_app.py, and is out of scope for this "
            f"dispatcher."
        )

    @staticmethod
    def _resolve_s3_output_path() -> str | None:
        explicit = os.environ.get("TWIN_SAGEMAKER_S3_OUTPUT_PATH")
        if explicit:
            return explicit
        bucket = os.environ.get("TWIN_SAGEMAKER_S3_BUCKET")
        if bucket:
            return f"s3://{bucket.strip('/')}/ai-twin-training"
        return None

    @staticmethod
    def _make_job_name(dev_id: str) -> str:
        import re
        import uuid

        sanitized = re.sub(r"[^a-zA-Z0-9-]", "-", dev_id).strip("-") or "dev"
        suffix = uuid.uuid4().hex[:8]
        name = f"{_JOB_NAME_PREFIX}-{sanitized}-{suffix}"
        return name[:_MAX_JOB_NAME_LEN]

    @staticmethod
    def _parse_s3_uri(uri: str) -> tuple[str, str]:
        if not uri.startswith("s3://"):
            raise RuntimeError(
                f"SageMakerTrainingDispatcher.sync_adapter_files: not an s3:// URI: {uri!r}"
            )
        rest = uri[len("s3://"):]
        bucket, _, prefix = rest.partition("/")
        return bucket, prefix
