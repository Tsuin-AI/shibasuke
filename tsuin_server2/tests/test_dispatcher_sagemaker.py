"""Tests for training.dispatcher_sagemaker (SageMakerTrainingDispatcher) -- TRN-01.

`boto3` is never talked to for real here — dispatcher_sagemaker.py imports
boto3 lazily inside each method precisely so it can be exercised via a fake
module injected into sys.modules, with no real AWS account/network call
required, mirroring test_dispatcher.py's fake `modal` module pattern.
"""

from __future__ import annotations

import inspect
import os
import sys
import types

import pytest

from training.dispatcher import TrainingDispatcher
from training.dispatcher_sagemaker import SageMakerTrainingDispatcher

_REQUIRED_ENV = {
    "TWIN_SAGEMAKER_ROLE_ARN": "arn:aws:iam::123456789012:role/SageMakerExecRole",
    "TWIN_SAGEMAKER_IMAGE_URI": "123456789012.dkr.ecr.us-east-2.amazonaws.com/ai-twin-train:latest",
    "TWIN_SAGEMAKER_S3_OUTPUT_PATH": "s3://ai-twin-bucket/output",
}

_S3_OBJECTS = {
    "adapters/demo-dev/v3/adapter_config.json": b'{"r": 4}',
    "adapters/demo-dev/v3/adapter_model.safetensors": b"\x00\x01\x02fake-weights",
    "adapters/demo-dev/v3/nested/extra.json": b"{}",
}

_DESCRIBE_FIXTURES = {
    "job-in-progress": {"TrainingJobStatus": "InProgress"},
    "job-stopping": {"TrainingJobStatus": "Stopping"},
    "job-completed": {
        "TrainingJobStatus": "Completed",
        "ModelArtifacts": {"S3ModelArtifacts": "s3://ai-twin-bucket/adapters/demo-dev/v3/output/model.tar.gz"},
        "HyperParameters": {"dev_id": "demo-dev", "version": "3"},
        "FinalMetricDataList": [{"MetricName": "train_loss", "Value": 0.15}],
    },
    "job-completed-no-metrics": {
        "TrainingJobStatus": "Completed",
        "ModelArtifacts": {"S3ModelArtifacts": "s3://ai-twin-bucket/adapters/demo-dev/v1/output/model.tar.gz"},
        "HyperParameters": {},
    },
    "job-failed": {"TrainingJobStatus": "Failed"},
    "job-stopped": {"TrainingJobStatus": "Stopped"},
}


@pytest.fixture
def sagemaker_env(monkeypatch):
    for k, v in _REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)


class _FakeSageMakerClient:
    def __init__(self, recorder):
        self._recorder = recorder

    def create_training_job(self, **kwargs):
        self._recorder["create_calls"].append(kwargs)
        return {"TrainingJobArn": f"arn:aws:sagemaker:us-east-2:123456789012:training-job/{kwargs['TrainingJobName']}"}

    def describe_training_job(self, TrainingJobName):
        self._recorder["describe_calls"].append(TrainingJobName)
        if TrainingJobName not in _DESCRIBE_FIXTURES:
            raise Exception(f"ValidationException: training job {TrainingJobName} does not exist")
        return _DESCRIBE_FIXTURES[TrainingJobName]


class _FakeS3Client:
    def __init__(self):
        self._objects = dict(_S3_OBJECTS)

    def list_objects_v2(self, Bucket, Prefix):
        return {"Contents": [{"Key": k} for k in self._objects if k.startswith(Prefix)]}

    def download_file(self, Bucket, Key, Filename):
        with open(Filename, "wb") as f:
            f.write(self._objects[Key])


@pytest.fixture
def fake_boto3(monkeypatch):
    recorder = {"create_calls": [], "describe_calls": [], "client_calls": []}
    sagemaker_client = _FakeSageMakerClient(recorder)
    s3_client = _FakeS3Client()

    def _client(service_name, region_name=None):
        recorder["client_calls"].append((service_name, region_name))
        if service_name == "sagemaker":
            return sagemaker_client
        if service_name == "s3":
            return s3_client
        raise ValueError(f"unexpected boto3 client service: {service_name}")

    fake = types.ModuleType("boto3")
    fake.client = _client

    monkeypatch.setitem(sys.modules, "boto3", fake)
    return recorder


# --- ABC + lazy-import hygiene ------------------------------------------------

def test_sagemaker_dispatcher_is_a_training_dispatcher():
    assert issubclass(SageMakerTrainingDispatcher, TrainingDispatcher)


def test_module_does_not_import_boto3_at_top_level():
    import training.dispatcher_sagemaker as mod

    source = inspect.getsource(mod)
    for line in source.splitlines():
        stripped = line.strip()
        if stripped == "import boto3" or stripped.startswith("import boto3 "):
            assert line.startswith((" ", "\t")), (
                "boto3 must be imported lazily inside each method, never at module top level"
            )


# --- dispatch: non-blocking, returns TrainingJobName --------------------------

def test_dispatch_returns_job_name_without_blocking(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    job_id = d.dispatch("demo-dev", {"rows": [], "version": 3})

    assert isinstance(job_id, str) and job_id
    assert len(fake_boto3["create_calls"]) == 1
    assert fake_boto3["create_calls"][0]["TrainingJobName"] == job_id
    # non-blocking: dispatch must never call describe_training_job or a waiter
    assert fake_boto3["describe_calls"] == []


def test_dispatch_job_name_is_sagemaker_legal_and_bounded(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    job_id = d.dispatch("demo-dev", {"rows": [], "version": 1})

    assert len(job_id) <= 63
    assert all(c.isalnum() or c == "-" for c in job_id)


def test_dispatch_passes_version_through_hyperparameters(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    d.dispatch("demo-dev", {"rows": [], "version": 7})

    kwargs = fake_boto3["create_calls"][0]
    assert kwargs["HyperParameters"]["version"] == "7"
    assert kwargs["HyperParameters"]["dev_id"] == "demo-dev"
    assert kwargs["RoleArn"] == _REQUIRED_ENV["TWIN_SAGEMAKER_ROLE_ARN"]
    assert kwargs["AlgorithmSpecification"]["TrainingImage"] == _REQUIRED_ENV["TWIN_SAGEMAKER_IMAGE_URI"]
    assert kwargs["OutputDataConfig"]["S3OutputPath"] == _REQUIRED_ENV["TWIN_SAGEMAKER_S3_OUTPUT_PATH"]


def test_dispatch_derives_output_path_from_bucket_when_no_explicit_path(fake_boto3, monkeypatch):
    monkeypatch.setenv("TWIN_SAGEMAKER_ROLE_ARN", _REQUIRED_ENV["TWIN_SAGEMAKER_ROLE_ARN"])
    monkeypatch.setenv("TWIN_SAGEMAKER_IMAGE_URI", _REQUIRED_ENV["TWIN_SAGEMAKER_IMAGE_URI"])
    monkeypatch.delenv("TWIN_SAGEMAKER_S3_OUTPUT_PATH", raising=False)
    monkeypatch.setenv("TWIN_SAGEMAKER_S3_BUCKET", "ai-twin-bucket")

    d = SageMakerTrainingDispatcher()
    d.dispatch("demo-dev", {"rows": [], "version": 1})

    kwargs = fake_boto3["create_calls"][0]
    assert kwargs["OutputDataConfig"]["S3OutputPath"].startswith("s3://ai-twin-bucket/")


# --- dispatch: missing required config raises an informative fix-it error ----

def test_dispatch_missing_role_arn_raises_informative_error(fake_boto3, monkeypatch):
    monkeypatch.setenv("TWIN_SAGEMAKER_IMAGE_URI", _REQUIRED_ENV["TWIN_SAGEMAKER_IMAGE_URI"])
    monkeypatch.setenv("TWIN_SAGEMAKER_S3_OUTPUT_PATH", _REQUIRED_ENV["TWIN_SAGEMAKER_S3_OUTPUT_PATH"])
    monkeypatch.delenv("TWIN_SAGEMAKER_ROLE_ARN", raising=False)

    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.dispatch("demo-dev", {"rows": [], "version": 1})

    msg = str(excinfo.value)
    assert "TWIN_SAGEMAKER_ROLE_ARN" in msg
    assert "modal_app.py" in msg or "deploy artifact" in msg
    assert fake_boto3["create_calls"] == []


def test_dispatch_missing_image_uri_raises_informative_error(fake_boto3, monkeypatch):
    monkeypatch.setenv("TWIN_SAGEMAKER_ROLE_ARN", _REQUIRED_ENV["TWIN_SAGEMAKER_ROLE_ARN"])
    monkeypatch.setenv("TWIN_SAGEMAKER_S3_OUTPUT_PATH", _REQUIRED_ENV["TWIN_SAGEMAKER_S3_OUTPUT_PATH"])
    monkeypatch.delenv("TWIN_SAGEMAKER_IMAGE_URI", raising=False)

    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.dispatch("demo-dev", {"rows": [], "version": 1})

    assert "TWIN_SAGEMAKER_IMAGE_URI" in str(excinfo.value)


def test_dispatch_missing_output_path_raises_informative_error(fake_boto3, monkeypatch):
    monkeypatch.setenv("TWIN_SAGEMAKER_ROLE_ARN", _REQUIRED_ENV["TWIN_SAGEMAKER_ROLE_ARN"])
    monkeypatch.setenv("TWIN_SAGEMAKER_IMAGE_URI", _REQUIRED_ENV["TWIN_SAGEMAKER_IMAGE_URI"])
    monkeypatch.delenv("TWIN_SAGEMAKER_S3_OUTPUT_PATH", raising=False)
    monkeypatch.delenv("TWIN_SAGEMAKER_S3_BUCKET", raising=False)

    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.dispatch("demo-dev", {"rows": [], "version": 1})

    assert "TWIN_SAGEMAKER_S3_OUTPUT_PATH" in str(excinfo.value)


# --- poll: status mapping, non-blocking (no waiter) ---------------------------

@pytest.mark.parametrize("job_id,expected", [
    ("job-in-progress", "running"),
    ("job-stopping", "running"),
    ("job-completed", "done"),
    ("job-failed", "failed"),
    ("job-stopped", "failed"),
])
def test_poll_maps_status(fake_boto3, sagemaker_env, job_id, expected):
    d = SageMakerTrainingDispatcher()
    assert d.poll(job_id) == expected
    assert fake_boto3["describe_calls"] == [job_id]


def test_poll_unknown_job_id_raises_informative_error_not_bare_exception(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.poll("no-such-job")
    assert "no-such-job" in str(excinfo.value)


# --- fetch_result: complete_job-compatible shape ------------------------------

def test_fetch_result_returns_complete_job_compatible_shape(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    result = d.fetch_result("job-completed")

    assert result["adapter_path"] == "s3://ai-twin-bucket/adapters/demo-dev/v3/output/model.tar.gz"
    assert result["version"] == 3
    assert result["metrics"] == {"train_loss": 0.15}


def test_fetch_result_defaults_version_and_metrics_when_absent(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    result = d.fetch_result("job-completed-no-metrics")

    assert result["version"] == 1
    assert result["metrics"] == {}


def test_fetch_result_unknown_job_id_raises_informative_error_not_bare_exception(fake_boto3, sagemaker_env):
    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.fetch_result("no-such-job")
    assert "no-such-job" in str(excinfo.value)


# --- sync_adapter_files: S3 download preserving structure ---------------------

def test_sync_adapter_files_downloads_all_objects_preserving_structure(fake_boto3, sagemaker_env, tmp_path):
    d = SageMakerTrainingDispatcher()
    local_dir = str(tmp_path / "synced")

    result = d.sync_adapter_files("s3://ai-twin-bucket/adapters/demo-dev/v3", local_dir)

    assert result == local_dir
    assert (tmp_path / "synced" / "adapter_config.json").read_bytes() == b'{"r": 4}'
    assert (tmp_path / "synced" / "adapter_model.safetensors").read_bytes() == (
        b"\x00\x01\x02fake-weights"
    )
    assert (tmp_path / "synced" / "nested" / "extra.json").read_bytes() == b"{}"


def test_sync_adapter_files_rejects_non_s3_uri(fake_boto3, sagemaker_env, tmp_path):
    d = SageMakerTrainingDispatcher()
    with pytest.raises(RuntimeError):
        d.sync_adapter_files("/not/an/s3/uri", str(tmp_path / "synced"))
