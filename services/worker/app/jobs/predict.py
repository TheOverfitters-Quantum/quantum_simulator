"""Prediction jobs (FR-09, FR-10): the published model, loaded once per version.

The API pins the model version when the job is created (``model_version_id``), so a
job always records exactly which model answered it, even if another version is
published while it waits. Bundles are hash-checked against the registry row before
unpickling (KD-08) and cached by version.

Each bundle's training domain is read from its metadata when it is loaded, and every
prediction is guarded against it (KD-16, ``app.ml.guard``): the metrics record where
the run falls (``domain``) and what was served.

A device may have an active few-shot adaptation for the version (KD-17), registered
through the API. It is read at every prediction, so registering or deactivating one
takes effect at once without reloading the bundle; the metrics record which one
(``adaptation``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import select

from quant_core.distributions import Distribution

logger = logging.getLogger(__name__)


class ModelUnavailable(Exception):
    """The pinned model version is gone or its bundle cannot be loaded; retrying won't help."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Prediction:
    distribution: Distribution
    metrics: dict
    model: dict


class ModelProvider:
    def __init__(self, jobs, store=None, max_cached: int = 2):
        self.jobs = jobs  # JobStore: engine + reflected model_versions table
        self.store = store
        self.max_cached = max_cached
        self._cache: dict[str, tuple] = {}

    def get(self, model_version_id: str):
        from app.ml.guard import training_domain
        from app.ml.registry import BundleError, load_bundle_uri

        if model_version_id in self._cache:
            return self._cache[model_version_id]
        mv = self.jobs.model_versions
        with self.jobs.engine.connect() as conn:
            row = conn.execute(select(mv).where(mv.c.id == model_version_id)).mappings().first()
        if row is None:
            raise ModelUnavailable("MODEL_NOT_FOUND", f"Model version {model_version_id} does not exist.")
        try:
            predictor, meta = load_bundle_uri(row["artifact_uri"], row["artifact_sha256"], self.store)
        except (BundleError, OSError, KeyError) as exc:
            raise ModelUnavailable("MODEL_BUNDLE_INVALID", f"{type(exc).__name__}: {exc}") from exc
        try:
            domain = training_domain(meta)
        except Exception:  # an old bundle without training metadata: predict unguarded
            logger.warning("model %s has no usable training domain; predictions are unguarded",
                           model_version_id, exc_info=True)
            domain = None
        info = {"id": str(row["id"]), "name": row["name"], "version": row["version"],
                "bundle_id": row["bundle_id"], "status": row["status"]}
        while len(self._cache) >= self.max_cached:
            self._cache.pop(next(iter(self._cache)))
        self._cache[model_version_id] = (predictor, info, domain)
        logger.info("loaded model %s v%s (%s)", info["name"], info["version"], info["bundle_id"])
        return predictor, info, domain

    def predict(self, model_version_id: str, qasm: str, device_id: str) -> Prediction:
        predictor, info, domain = self.get(model_version_id)
        adaptation = self.jobs.active_adaptation(model_version_id, device_id)
        if adaptation is None:
            predictor.twin.device_shifts.pop(device_id, None)
        else:
            predictor.twin.device_shifts[device_id] = (adaptation["shift_theta"], adaptation["shift_phi"])
        out = predictor.predict(qasm, device_id, domain=domain)
        metrics = {k: out[k] for k in ("expected_error_tvd", "upper_bound_tvd", "upper_bound_tvd_device",
                                       "coverage_target", "reliability", "domain")}
        metrics["model_shots"] = predictor.shots
        metrics["adaptation"] = None if adaptation is None else {
            "id": str(adaptation["id"]), "shift": [adaptation["shift_theta"], adaptation["shift_phi"]]}
        return Prediction(Distribution.from_dict(out["distribution"]), metrics, info)
