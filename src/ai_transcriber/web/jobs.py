from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from typing import Callable

from ai_transcriber.utils.redaction import redact_diagnostic

from .models import Job


logger = logging.getLogger(__name__)


class JobManager:
    MAX_JOBS = 20

    def __init__(self, database: Path | None = None) -> None:
        self._database = database
        self._jobs: dict[str, Job] = {}
        self._waiting: dict[str, Callable[[], None]] = {}
        self._lock = threading.RLock()
        self._ownership: sqlite3.Connection | None = None
        self._draining = False
        self._worker: ThreadPoolExecutor | None = None

    def start(self, restore: Callable[[Job, dict], None]) -> None:
        if self._database is None:
            return

        ownership = sqlite3.connect(
            self._database.with_suffix(".lock.sqlite3"), timeout=0, check_same_thread=False,
        )
        try:
            ownership.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error:
            ownership.close()
            raise RuntimeError("Could not lock the queue data directory") from None
        self._ownership = ownership

        try:
            with self._lock, closing(sqlite3.connect(self._database)) as db, db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        snapshot TEXT NOT NULL,
                        payload TEXT
                    )
                """)
                for snapshot, payload in db.execute(
                    "SELECT snapshot, payload FROM jobs ORDER BY rowid"
                ).fetchall():
                    saved = json.loads(snapshot)
                    job = Job(**saved)
                    self._jobs[job.id] = job
                    if job.status == "running":
                        if "bitrix_state" not in saved and job.current_step == "Sending result":
                            job.bitrix_state = "creating"
                        self.update(job.id, status="interrupted", current_step="Interrupted",
                                    error="The server stopped during processing")
                    elif job.status == "queued":
                        self.run(job.id, lambda job=job, data=json.loads(payload): restore(job, data))
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker:
            worker.shutdown(cancel_futures=True)
        with self._lock:
            self._draining = False
            self._waiting.clear()
            self._jobs.clear()
            if self._ownership is not None:
                self._ownership.close()
                self._ownership = None

    def create(self, filename: str) -> Job:
        safe_filename = filename.split("/")[-1].split("\\")[-1][:200]
        job = Job(id=uuid.uuid4().hex, filename=safe_filename)
        with self._lock:
            if len(self.active_ids()) >= self.MAX_JOBS:
                raise RuntimeError("Job queue is full; try again after a job finishes")
            self._jobs[job.id] = job
            if self._database is None:
                completed = [key for key, value in self._jobs.items()
                             if value.status in ("completed", "failed", "cancelled", "interrupted")]
                for key in completed[:max(0, len(self._jobs) - self.MAX_JOBS)]:
                    self._jobs.pop(key)
        return job

    def active_ids(self) -> set[str]:
        with self._lock:
            return {key for key, job in self._jobs.items()
                    if job.status in ("queued", "running")}

    def discard(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    @staticmethod
    def _snapshot(job: Job) -> dict:
        data = {field.name: getattr(job, field.name) for field in fields(job)
                if field.name not in ("transcript_text", "summary_text", "checkpoint")}
        data["logs"] = list(job.logs)
        return data

    def snapshot(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if self._database and job.status == "queued" and job_id not in self._waiting:
                return None
            data = self._snapshot(job)
            data.pop("bitrix_destination")
            data["queue_position"] = (
                list(self._waiting).index(job_id) + 1 if job_id in self._waiting else None
            )
            return data

    def list_jobs(self, limit: int, offset: int) -> list[dict]:
        with self._lock:
            active = [job for job in self._jobs.values() if job.status == "running"]
            active.extend(self._jobs[job_id] for job_id in self._waiting)
            history = [job for job in reversed(self._jobs.values())
                       if job.status not in ("queued", "running")]
            summaries = []
            for job in (active + history)[offset:offset + limit]:
                summary = self.snapshot(job.id)
                summary.pop("logs")
                summaries.append(summary)
            return summaries

    def checkpoint(self, job: Job) -> None:
        if self._database is None:
            return
        with self._lock, closing(sqlite3.connect(self._database)) as db, db:
            snapshot = json.dumps(self._snapshot(job))
            db.execute("UPDATE jobs SET snapshot = ? WHERE id = ?", (snapshot, job.id))

    def update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                if kwargs.get("status") in ("completed", "failed", "cancelled", "interrupted"):
                    kwargs["finished_at"] = time.time()
                previous = {key: getattr(job, key) for key in kwargs}
                for key, value in kwargs.items():
                    setattr(job, key, value)
                try:
                    self.checkpoint(job)
                except sqlite3.Error:
                    for key, value in previous.items():
                        setattr(job, key, value)
                    raise

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._waiting:
                return False
            self.update(job_id, status="cancelled", current_step="Cancelled")
            del self._waiting[job_id]
            return True

    def payload(self, job_id: str) -> dict | None:
        with self._lock, closing(sqlite3.connect(self._database)) as db:
            row = db.execute("SELECT payload FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def retry(self, job_id: str, prepare: Callable[[Job, dict], Callable[[], None]]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.status not in ("failed", "interrupted", "cancelled"):
                raise ValueError("This job cannot be retried")
            if len(self.active_ids()) >= self.MAX_JOBS:
                raise RuntimeError("Job queue is full; try again after a job finishes")
            payload = self.payload(job_id)
            if payload is None:
                raise ValueError("Settings for this job are unavailable")
            fn = prepare(job, payload)
            queued = dict(self._snapshot(job), status="queued", current_step="Queued",
                          error=None, progress=0, finished_at=None)
            with closing(sqlite3.connect(self._database)) as db, db:
                db.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?)",
                           (job_id, json.dumps(queued), json.dumps(payload)))
            for key, value in queued.items():
                setattr(job, key, value)
            self._jobs.pop(job_id)
            self._jobs[job_id] = job
            self.run(job_id, fn)

    def expire(self, cutoff: float, remove_files: Callable[[Job], None]) -> None:
        with self._lock, closing(sqlite3.connect(self._database)) as db:
            for job in list(self._jobs.values()):
                if job.status in ("queued", "running"):
                    continue
                if job.finished_at is None:
                    self.update(job.id, finished_at=time.time())
                elif job.finished_at < cutoff:
                    try:
                        remove_files(job)
                    except OSError:
                        logger.warning("Could not remove expired files for job %s", job.id)
                        continue
                    with db:
                        db.execute("DELETE FROM jobs WHERE id = ?", (job.id,))
                    self._jobs.pop(job.id)

    def run(self, job_id: str, fn: Callable[[], None], payload: dict | None = None) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if self._database and payload is not None:
                with closing(sqlite3.connect(self._database)) as db, db:
                    db.execute("INSERT INTO jobs VALUES (?, ?, ?)",
                               (job_id, json.dumps(self._snapshot(job)), json.dumps(payload)))
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcriber")
            self._waiting[job_id] = fn
            if not self._draining:
                self._draining = True
                self._worker.submit(self._drain)

    def _drain(self) -> None:
        while True:
            with self._lock:
                if self._worker is None or not self._waiting:
                    self._draining = False
                    return
                job_id = next(iter(self._waiting))
                fn = self._waiting.pop(job_id)
                job = self._jobs[job_id]
                try:
                    self.update(job_id, status="running")
                except sqlite3.Error:
                    self._report_storage_error(job)
                    continue
            try:
                self._execute(job, fn)
            except sqlite3.Error:
                with self._lock:
                    self._report_storage_error(job)

    @staticmethod
    def _report_storage_error(job: Job) -> None:
        logger.error("Could not persist queue status for job %s", job.id)
        job.status = "interrupted"
        job.current_step = "Interrupted"
        job.error = "Could not save processing status to the queue"

    def _execute(self, job: Job, fn: Callable[[], None]) -> None:
        try:
            fn()
        except sqlite3.Error:
            raise
        except Exception as exc:
            error = redact_diagnostic(exc)
            job.log(f"ERROR: {error}")
            self.update(job.id, status="failed", current_step="Failed", error=error)
        else:
            self.update(job.id, status="completed", progress=100, current_step="Completed")
