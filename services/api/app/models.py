"""PostgreSQL form of the HLD 3.5.3 conceptual schema.

Domain model of Analysis Report 4.3 (quantum circuit, circuit features, calibration
snapshot, analysis session) plus the tables added since: user, simulation job, model
version, device comparison and device adaptation.

A schema change = a new Alembic migration (services/api/alembic).
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import relationship

from app.db import Base, JSONType


def _uuid() -> str:
    return str(uuid.uuid4())


def _now():
    return datetime.now(timezone.utc)


def _id_column():
    return Column(Uuid(as_uuid=False), primary_key=True, default=_uuid)


def _owner_column(table: str):
    return Column(Uuid(as_uuid=False), ForeignKey("users.id", name=f"fk_{table}_owner_id"),
                  nullable=True, index=True)


USER_ROLES = ("user", "model_manager", "admin")


class User(Base):
    """User (SS-03). Passwords are argon2 hashes, never stored or logged in clear.

    Roles: ``user`` (own circuits, jobs and reports), ``model_manager`` (also writes the
    model registry), ``admin`` (everything, and user management). ``token_version`` is
    in every token: bumping it (password change, reset, deactivation) revokes them all.
    """

    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role IN ('user', 'model_manager', 'admin')", name="ck_users_role"),)

    id = _id_column()
    email = Column(String(320), nullable=False, unique=True)  # stored lower-case
    password_hash = Column(String, nullable=False)
    role = Column(String, nullable=False, default="user")
    is_active = Column(Boolean, nullable=False, default=True)
    token_version = Column(Integer, nullable=False, default=0)
    failed_logins = Column(Integer, nullable=False, default=0)
    locked_until = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    last_login_at = Column(DateTime(timezone=True), nullable=True)


class Circuit(Base):
    """Quantum circuit. circuit_hash: FR-01 acceptance criterion — same circuit → same hash."""

    __tablename__ = "circuits"

    id = _id_column()
    circuit_hash = Column(String(64), unique=True, nullable=False, index=True)
    qasm_text = Column(Text, nullable=False)
    num_qubits = Column(Integer, nullable=False)
    num_clbits = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)

    features = relationship("CircuitFeature", back_populates="circuit", uselist=False)


class CircuitFeature(Base):
    """Circuit features (FR-04) — of the logical circuit, independent of the device."""

    __tablename__ = "circuit_features"

    id = _id_column()
    circuit_id = Column(
        Uuid(as_uuid=False), ForeignKey("circuits.id"), nullable=False, unique=True
    )
    depth = Column(Integer, nullable=False)
    gate_count_total = Column(Integer, nullable=False)
    single_qubit_gate_count = Column(Integer, nullable=False)
    two_qubit_gate_count = Column(Integer, nullable=False)
    multi_qubit_gate_count = Column(Integer, nullable=False)
    cx_count = Column(Integer, nullable=False)
    measurement_count = Column(Integer, nullable=False)

    circuit = relationship("Circuit", back_populates="features")


class CalibrationSnapshot(Base):
    """Calibration snapshot — append-only (HLD 3.5.4).

    The same calibration of the same device (device_id + checksum) is never written twice.
    calibrated_at is the device's calibration date; fetched_at is when the data was read.
    """

    __tablename__ = "calibration_snapshots"
    __table_args__ = (UniqueConstraint("device_id", "checksum"),)

    id = _id_column()
    device_id = Column(String, nullable=False, index=True)
    source = Column(String, nullable=False)
    num_qubits = Column(Integer, nullable=False)
    calibrated_at = Column(DateTime(timezone=True), nullable=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    checksum = Column(String(64), nullable=False)
    basis_gates = Column(JSONType, nullable=False)
    coupling_map = Column(JSONType, nullable=False)

    qubits = relationship(
        "QubitCalibration", order_by="QubitCalibration.qubit", cascade="all, delete-orphan"
    )
    gates = relationship("GateCalibration", cascade="all, delete-orphan")


class QubitCalibration(Base):
    """Per-qubit calibration. A missing value is NULL, never made up (A-02)."""

    __tablename__ = "qubit_calibrations"
    __table_args__ = (UniqueConstraint("snapshot_id", "qubit"),)

    id = _id_column()
    snapshot_id = Column(
        Uuid(as_uuid=False), ForeignKey("calibration_snapshots.id"), nullable=False, index=True
    )
    qubit = Column(Integer, nullable=False)
    t1_us = Column(Float)
    t2_us = Column(Float)
    frequency_ghz = Column(Float)
    readout_error = Column(Float)
    prob_meas0_prep1 = Column(Float)
    prob_meas1_prep0 = Column(Float)
    readout_length_ns = Column(Float)


class GateCalibration(Base):
    """Per-gate and per-coupler calibration; qubits is an ordered list (e.g. [0, 1])."""

    __tablename__ = "gate_calibrations"

    id = _id_column()
    snapshot_id = Column(
        Uuid(as_uuid=False), ForeignKey("calibration_snapshots.id"), nullable=False, index=True
    )
    gate = Column(String, nullable=False)
    qubits = Column(JSONType, nullable=False)
    error = Column(Float)
    duration_ns = Column(Float)


class CircuitTranspilation(Base):
    """The circuit transpiled to one device calibration (FR-04, FR-05).

    Same circuit + same snapshot + same transpiler settings → one row.
    """

    __tablename__ = "circuit_transpilations"
    __table_args__ = (
        UniqueConstraint(
            "circuit_id", "calibration_snapshot_id", "optimization_level", "seed_transpiler"
        ),
    )

    id = _id_column()
    circuit_id = Column(Uuid(as_uuid=False), ForeignKey("circuits.id"), nullable=False)
    calibration_snapshot_id = Column(
        Uuid(as_uuid=False), ForeignKey("calibration_snapshots.id"), nullable=False
    )
    optimization_level = Column(Integer, nullable=False)
    seed_transpiler = Column(Integer, nullable=False)
    depth = Column(Integer, nullable=False)
    gate_count_total = Column(Integer, nullable=False)
    two_qubit_gate_count = Column(Integer, nullable=False)
    initial_layout = Column(JSONType, nullable=False)
    final_layout = Column(JSONType, nullable=False)
    active_qubits = Column(JSONType, nullable=False)


class AnalysisSession(Base):
    """Analysis session — circuit + device calibration + model context.

    Analysis Report 4.3: an analysis session analyses exactly one circuit.
    """

    __tablename__ = "analysis_sessions"

    id = _id_column()
    circuit_id = Column(Uuid(as_uuid=False), ForeignKey("circuits.id"), nullable=False)
    device_id = Column(String, nullable=False)
    calibration_snapshot_id = Column(
        Uuid(as_uuid=False), ForeignKey("calibration_snapshots.id"), nullable=False
    )
    transpilation_id = Column(
        Uuid(as_uuid=False), ForeignKey("circuit_transpilations.id"), nullable=False
    )
    status = Column(String, nullable=False, default="validated")
    owner_id = _owner_column("analysis_sessions")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)

    circuit = relationship("Circuit")
    calibration_snapshot = relationship("CalibrationSnapshot")
    transpilation = relationship("CircuitTranspilation")


MODEL_STATUSES = ("draft", "published", "archived")


class ModelVersion(Base):
    """Model version (FR-15): one registered model bundle and its publishing state.

    The bundle (fitted model + metadata.json) stays in the model store; this row keeps
    where it is (``artifact_uri``), its hash (checked before loading), what it was
    trained on, with which code, and how it scored. ``version`` counts up per ``name``.

    Lifecycle: draft → published → archived. At most one published version per name
    (partial unique index); publishing another archives the current one, and
    re-publishing an archived version is a rollback.
    """

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("name", "version"),
        Index(
            "uq_model_versions_one_published",
            "name",
            unique=True,
            postgresql_where=text("status = 'published'"),
            sqlite_where=text("status = 'published'"),
        ),
    )

    id = _id_column()
    name = Column(String, nullable=False, index=True)
    version = Column(Integer, nullable=False)
    bundle_id = Column(String, nullable=False, unique=True)
    status = Column(String, nullable=False, default="draft")
    artifact_uri = Column(Text, nullable=False)
    artifact_sha256 = Column(String(64), nullable=False)
    configuration = Column(JSONType, nullable=False)
    training = Column(JSONType, nullable=False)
    metrics = Column(JSONType, nullable=False)
    versions = Column(JSONType, nullable=False)
    code = Column(JSONType, nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    published_at = Column(DateTime(timezone=True), nullable=True)
    archived_at = Column(DateTime(timezone=True), nullable=True)


SIMULATION_KINDS = ("ideal", "baseline", "prediction")
JOB_STATUSES = ("queued", "running", "succeeded", "failed")


class SimulationJob(Base):
    """Simulation job (SS-10, FR-07/08/09/10): one asynchronous job for an analysis session.

    ``kinds`` says what to compute: ``ideal``, ``baseline`` and/or ``prediction`` (the
    ML model; ``model_version_id`` pins the version, chosen when the job is created).

    This row is the source of truth for the job; Redis only carries its id to a worker.
    Lifecycle: queued → running → succeeded | failed. A worker claims a queued job with a
    conditional update (so a duplicate delivery runs nothing), holds a lease it renews by
    heartbeat, and a job whose lease ran out goes back to the queue until
    ``max_attempts``. Distributions go to the object store; ``results`` keeps their keys
    and hashes, ``metrics`` the comparisons (FR-11).
    """

    __tablename__ = "simulation_jobs"

    id = _id_column()
    analysis_session_id = Column(
        Uuid(as_uuid=False), ForeignKey("analysis_sessions.id"), nullable=False, index=True
    )
    kinds = Column(JSONType, nullable=False)
    model_version_id = Column(Uuid(as_uuid=False), ForeignKey("model_versions.id", name="fk_simulation_jobs_model_version_id"), nullable=True)
    shots = Column(Integer, nullable=False)
    seed = Column(Integer, nullable=False)
    owner_id = _owner_column("simulation_jobs")
    comparison_id = Column(Uuid(as_uuid=False), ForeignKey("comparisons.id", name="fk_simulation_jobs_comparison_id"),
                           nullable=True, index=True)
    status = Column(String, nullable=False, default="queued", index=True)
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=3)
    worker_id = Column(String, nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    error_code = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    results = Column(JSONType, nullable=True)
    metrics = Column(JSONType, nullable=True)
    info = Column(JSONType, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    enqueued_at = Column(DateTime(timezone=True), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    analysis_session = relationship("AnalysisSession")


class Comparison(Base):
    """Device comparison (KD-13): one circuit predicted on several devices.

    Each device that can run the circuit gets its own analysis session and an
    ideal + baseline + prediction job (``SimulationJob.comparison_id``), all with the
    same shots, seed and pinned model version so that only the device differs. Devices
    the circuit does not fit are kept in ``excluded`` with the reason. The status and
    the ranking are derived from the jobs when read.
    """

    __tablename__ = "comparisons"

    id = _id_column()
    owner_id = _owner_column("comparisons")
    circuit_id = Column(Uuid(as_uuid=False), ForeignKey("circuits.id"), nullable=False)
    device_ids = Column(JSONType, nullable=False)  # as requested, in order
    excluded = Column(JSONType, nullable=False, default=dict)  # device_id -> {code, message}
    model_version_id = Column(Uuid(as_uuid=False), ForeignKey("model_versions.id", name="fk_comparisons_model_version_id"),
                              nullable=False)
    shots = Column(Integer, nullable=False)
    seed = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)

    circuit = relationship("Circuit")
    jobs = relationship("SimulationJob", order_by="SimulationJob.created_at")


class DeviceAdaptation(Base):
    """Device adaptation (KD-17): a model version's few-shot shift for one device.

    Fitted offline from circuits measured on the device (``python -m app.ml.registry
    adapt``) and registered here by a model manager, like a bundle. ``shift_theta`` and
    ``shift_phi`` move the twin's two intercepts on that device; ``evidence`` keeps the
    calibration circuits and the held-out check that decided ``accepted``.

    Only an accepted adaptation can be active, and at most one per (model version,
    device) is (partial unique index); registering a new accepted one deactivates the
    previous one. The worker reads the active one at every prediction.
    """

    __tablename__ = "device_adaptations"
    __table_args__ = (
        Index(
            "uq_device_adaptations_one_active",
            "model_version_id",
            "device_id",
            unique=True,
            postgresql_where=text("active"),
            sqlite_where=text("active = 1"),
        ),
        CheckConstraint("accepted OR NOT active", name="ck_device_adaptations_active_accepted"),
    )

    id = _id_column()
    model_version_id = Column(Uuid(as_uuid=False), ForeignKey("model_versions.id", name="fk_device_adaptations_model_version_id"),
                              nullable=False, index=True)
    device_id = Column(String, nullable=False)
    shift_theta = Column(Float, nullable=False)
    shift_phi = Column(Float, nullable=False)
    accepted = Column(Boolean, nullable=False)
    active = Column(Boolean, nullable=False, default=False)
    evidence = Column(JSONType, nullable=False)
    measurements_sha256 = Column(String(64), nullable=False)
    owner_id = _owner_column("device_adaptations")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    deactivated_at = Column(DateTime(timezone=True), nullable=True)
