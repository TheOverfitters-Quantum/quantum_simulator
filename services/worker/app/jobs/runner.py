"""The worker loop (SS-10, HLD 3.7.2): take a job id, claim it, hold a lease, run, store.

* **Claim** is a conditional update (``queued`` → ``running``); a duplicate delivery or a
  job another worker already took is skipped.
* **Lease and heartbeat**: a claimed job carries ``lease_expires_at``; a background
  thread renews it. If the worker dies, the lease runs out and any worker's reaper puts
  the job back in the queue (or fails it after ``max_attempts``).
* **Errors**: a problem with the input (bad circuit, unknown device, a circuit too big
  to simulate) fails the job at once with its code; anything else is retried until ``max_attempts``.
* **Results**: distributions go to the object store under ``simulations/<job>/``
  (canonical gzipped JSON, so a retry writes the same bytes); the row keeps keys and
  hashes. A worker that lost its lease does not overwrite the row.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from datetime import timedelta
from typing import Callable, Optional

from quant_core.calibration import UnknownDeviceError
from quant_core.circuits import CircuitError
from quant_core.distributions import DistributionError
from quant_core.simulation import SimulationTooLarge
from quant_core.storage import ObjectStore, put_json

from app.jobs.predict import ModelProvider, ModelUnavailable
from app.jobs.queue import JobQueue
from app.jobs.simulate import SimulationOutput, simulate
from app.jobs.store import JobContext, JobStore

logger = logging.getLogger(__name__)

PERMANENT_ERRORS = (CircuitError, UnknownDeviceError, DistributionError, SimulationTooLarge, ModelUnavailable)


def _versions() -> dict:
    from importlib import metadata

    out = {}
    for pkg in ("quant-core", "qiskit", "qiskit-aer"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "unknown"
    return out


class Worker:
    def __init__(
        self,
        jobs: JobStore,
        queue: JobQueue,
        store: ObjectStore,
        worker_id: Optional[str] = None,
        lease: timedelta = timedelta(seconds=60),
        heartbeat_every: float = 15.0,
        requeue_after: timedelta = timedelta(minutes=5),
        reap_every: float = 30.0,
        compute: Callable[..., SimulationOutput] = simulate,
        models: Optional[ModelProvider] = None,
    ):
        self.jobs, self.queue, self.store = jobs, queue, store
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.lease, self.heartbeat_every = lease, heartbeat_every
        self.requeue_after, self.reap_every = requeue_after, reap_every
        self.compute = compute
        self.models = models if models is not None else ModelProvider(jobs, store)
        self._last_reap = 0.0

    # --- one step -------------------------------------------------------------

    def run_once(self, timeout: float = 5.0) -> Optional[str]:
        """Reap if due, then wait up to ``timeout`` for one job id and process it.

        Returns the job id handled, or None if nothing ran (empty queue, or a duplicate).
        """
        if time.monotonic() - self._last_reap >= self.reap_every:
            self.reap()
        job_id = self.queue.pop(timeout)
        if job_id is None:
            return None
        if not self.jobs.claim(job_id, self.worker_id, self.lease):
            logger.info("job %s not claimable (duplicate or taken); skipped", job_id)
            return None
        self.process(job_id)
        return job_id

    def reap(self) -> None:
        self._last_reap = time.monotonic()
        push, failed = self.jobs.reap(self.requeue_after)
        for job_id in push:
            self.queue.push(job_id)
        if push or failed:
            logger.warning("reaper: re-queued %s, failed %s", push, failed)

    # --- a claimed job --------------------------------------------------------

    def process(self, job_id: str) -> None:
        stop = threading.Event()
        lost = threading.Event()

        def beat():
            while not stop.wait(self.heartbeat_every):
                if not self.jobs.heartbeat(job_id, self.worker_id, self.lease):
                    lost.set()
                    return

        hb = threading.Thread(target=beat, name=f"heartbeat-{job_id[:8]}", daemon=True)
        hb.start()
        ctx: Optional[JobContext] = None
        try:
            ctx = self.jobs.context(job_id)
            started = time.perf_counter()
            out = self.compute(
                ctx.qasm, ctx.device_id, ctx.kinds, ctx.shots, ctx.seed,
                ctx.optimization_level, ctx.seed_transpiler, ctx.initial_layout,
            )
            if "prediction" in ctx.kinds:
                self._predict(ctx, out)
            results = {}
            for kind, dist in out.distributions.items():
                ref = put_json(self.store, f"simulations/{job_id}/{kind}.json.gz", dist.to_dict())
                results[kind] = {"key": ref.key, "uri": ref.uri, "sha256": ref.sha256, "size": ref.size,
                                 "num_outcomes": len(dist.probs), "shots": dist.shots}
            info = {**out.info, "worker_id": self.worker_id, "attempt": ctx.attempts, "versions": _versions(),
                    "elapsed_s": round(time.perf_counter() - started, 4)}
            stop.set()
            if lost.is_set() or not self.jobs.succeed(job_id, self.worker_id, results, out.metrics, info):
                logger.warning("job %s: lease lost before finishing; result not recorded", job_id)
            else:
                logger.info("job %s succeeded in %.2fs", job_id, info["elapsed_s"])
        except PERMANENT_ERRORS as exc:
            stop.set()
            code = getattr(exc, "code", None) or type(exc).__name__.upper()
            self.jobs.fail(job_id, self.worker_id, code, str(exc))
            logger.info("job %s failed: %s", job_id, code)
        except Exception as exc:  # noqa: BLE001 — anything else may be transient
            stop.set()
            attempts = ctx.attempts if ctx else 1
            max_attempts = ctx.max_attempts if ctx else 1
            message = f"{type(exc).__name__}: {exc}"
            if attempts < max_attempts and self.jobs.requeue(job_id, self.worker_id, "WORKER_ERROR", message):
                self.queue.push(job_id)
                logger.warning("job %s attempt %d failed, re-queued: %s", job_id, attempts, message)
            else:
                self.jobs.fail(job_id, self.worker_id, "WORKER_ERROR", message)
                logger.exception("job %s failed after %d attempts", job_id, attempts)
        finally:
            stop.set()
            hb.join(timeout=5)

    def _predict(self, ctx: JobContext, out: SimulationOutput) -> None:
        """Add the model's distribution, its uncertainty and its distance to the others."""
        from quant_core.metrics import compare

        if not ctx.model_version_id:
            raise ModelUnavailable("MODEL_NOT_PINNED", "Prediction job has no model_version_id.")
        started = time.perf_counter()
        pred = self.models.predict(ctx.model_version_id, ctx.qasm, ctx.device_id)
        out.distributions["prediction"] = pred.distribution
        out.metrics["prediction"] = pred.metrics
        for other in ("baseline", "ideal"):
            if other in out.distributions:
                out.metrics[f"prediction_vs_{other}"] = compare(pred.distribution, out.distributions[other])
        out.info["model"] = pred.model
        out.info.setdefault("timings_s", {})["prediction"] = round(time.perf_counter() - started, 4)

    # --- the loop -------------------------------------------------------------

    def run_forever(self, stop: Optional[threading.Event] = None, timeout: float = 5.0) -> None:
        stop = stop or threading.Event()
        logger.info("worker %s started", self.worker_id)
        while not stop.is_set():
            try:
                self.run_once(timeout)
            except Exception:  # noqa: BLE001 — keep the loop alive across DB/Redis blips
                logger.exception("worker loop error; retrying in 2 s")
                stop.wait(2.0)
        logger.info("worker %s stopped", self.worker_id)
