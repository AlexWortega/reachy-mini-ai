"""Background job manager for long-running tasks."""

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

from .config import Config

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobInfo:
    id: str
    name: str
    status: JobStatus
    result: Optional[str] = None
    error: Optional[str] = None


class BackgroundJobManager:
    """Manages background tasks using a thread pool."""

    def __init__(self, config: Config) -> None:
        self._executor = ThreadPoolExecutor(max_workers=config.max_concurrent_jobs)
        self._jobs: dict[str, tuple[str, Future[str]]] = {}
        self._lock = threading.Lock()

    def submit(self, name: str, func: Callable[[], str]) -> str:
        job_id = str(uuid.uuid4())[:8]
        future = self._executor.submit(func)
        with self._lock:
            self._jobs[job_id] = (name, future)
        logger.info(f"Background job submitted: {job_id} ({name})")
        return job_id

    def get_status(self, job_id: str) -> Optional[JobInfo]:
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None:
            return None
        name, future = entry
        if future.cancelled():
            return JobInfo(id=job_id, name=name, status=JobStatus.CANCELLED)
        if future.running() or not future.done():
            return JobInfo(id=job_id, name=name, status=JobStatus.PENDING)
        try:
            result = future.result(timeout=0)
            return JobInfo(id=job_id, name=name, status=JobStatus.COMPLETED, result=result)
        except Exception as e:
            return JobInfo(id=job_id, name=name, status=JobStatus.FAILED, error=str(e))

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None:
            return False
        _, future = entry
        return future.cancel()

    def list_jobs(self) -> list[JobInfo]:
        with self._lock:
            job_ids = list(self._jobs.keys())
        return [info for jid in job_ids if (info := self.get_status(jid)) is not None]

    def get_completed_results(self) -> list[JobInfo]:
        return [j for j in self.list_jobs() if j.status == JobStatus.COMPLETED]

    def cleanup_completed(self) -> int:
        to_remove = []
        with self._lock:
            for job_id, (_name, future) in self._jobs.items():
                if future.done() or future.cancelled():
                    to_remove.append(job_id)
            for job_id in to_remove:
                del self._jobs[job_id]
        return len(to_remove)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        logger.info("Background job manager shut down.")
