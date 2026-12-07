"""Database engine & SQLAlchemy ORM models (PostgreSQL primary + SQLite local fallback)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_URL = f"sqlite:///{(PROJECT_ROOT / 'backend' / 'database' / 'trackvision.db').as_posix()}"

DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL)

connect_args = {"check_same_thread": False, "timeout": 30} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    role = Column(String(32), default="admin")
    password_hash = Column(String(256), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class VideoAsset(Base):
    __tablename__ = "video_assets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(160), nullable=False)
    camera_location = Column(String(80), default="Shopping Mall")
    source_type = Column(String(32), default="upload")  # "upload" | "dataset"
    file_path = Column(Text, nullable=False)
    gt_path = Column(Text, nullable=True)
    resolution = Column(String(32), default="960x540")
    width = Column(Integer, default=960)
    height = Column(Integer, default=540)
    fps = Column(Float, default=20.0)
    duration_sec = Column(Float, default=0.0)
    frame_count = Column(Integer, default=0)
    environment_condition = Column(String(32), default="normal")
    environment_details = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    jobs = relationship("ProcessingJob", back_populates="video", cascade="all, delete-orphan")


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("video_assets.id"), nullable=False)
    profile_code = Column(String(16), default="E6")
    status = Column(String(32), default="queued")  # queued | processing | completed | failed
    progress_pct = Column(Float, default=0.0)
    error_message = Column(Text, nullable=True)

    processed_video_url = Column(Text, nullable=True)
    telemetry_path = Column(Text, nullable=True)

    preprocessing_config = Column(JSON, default=dict)
    augmentation_config = Column(JSON, default=dict)
    tracking_config = Column(JSON, default=dict)

    # Measured results
    unique_people_tracked = Column(Integer, default=0)
    peak_concurrent_people = Column(Integer, default=0)
    avg_detected_people = Column(Float, default=0.0)
    identity_switches = Column(Integer, default=0)
    processing_fps = Column(Float, default=0.0)
    mota = Column(Float, default=0.0)
    idf1 = Column(Float, default=0.0)
    motp = Column(Float, default=0.0)
    precision = Column(Float, default=0.0)
    recall = Column(Float, default=0.0)
    summary_json = Column(JSON, default=dict)

    created_at = Column(DateTime(timezone=True), default=utcnow)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    video = relationship("VideoAsset", back_populates="jobs")


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(Integer, primary_key=True, index=True)
    suite_id = Column(String(64), index=True, nullable=False)
    code = Column(String(16), nullable=False)
    name = Column(String(160), nullable=False)
    preprocessing_label = Column(String(120), nullable=False)
    augmentation_label = Column(String(120), nullable=False)
    mota_mean = Column(Float, nullable=False)
    mota_std = Column(Float, default=0.0)
    idf1_mean = Column(Float, nullable=False)
    idf1_std = Column(Float, default=0.0)
    id_switches_mean = Column(Float, nullable=False)
    fps_mean = Column(Float, nullable=False)
    precision_mean = Column(Float, default=0.0)
    recall_mean = Column(Float, default=0.0)
    details = Column(JSON, default=dict)
    is_recommended = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
