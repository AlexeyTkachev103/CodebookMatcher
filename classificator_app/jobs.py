from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from threading import Event, Lock, Thread
from typing import Any, Callable
from uuid import uuid4


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    settings: dict[str, Any]
    status: str = 'running'
    logs: list[str] = field(default_factory=list)
    downloads: list[dict[str, str]] = field(default_factory=list)
    result: Any = None
    error: str = ''
    created_at: str = field(default_factory=lambda: datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    updated_at: str = field(default_factory=lambda: datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    _cancel: Event = field(default_factory=Event, repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False)
    _thread: Thread | None = field(default=None, repr=False)

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime('%H:%M:%S')
        with self._lock:
            self.logs.append(f'[{stamp}] {message}')
            self.updated_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def log_row(self, current: int, total: int, message: str) -> None:
        self.log(f'row {current}/{total}: {message}')

    def add_download(self, name: str, label: str) -> None:
        with self._lock:
            self.downloads.append({'name': name, 'label': label})
            self.updated_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def cancel(self) -> None:
        self._cancel.set()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled():
            raise JobCancelled()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                'id': self.id,
                'kind': self.kind,
                'status': self.status,
                'settings': dict(self.settings),
                'logs': list(self.logs),
                'downloads': list(self.downloads),
                'error': self.error,
                'created_at': self.created_at,
                'updated_at': self.updated_at,
                'result': self.result,
            }


class JobManager:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()

    def start(self, kind: str, settings: dict[str, Any], fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid4().hex[:12], kind=kind, settings=settings)
        with self._lock:
            self._jobs[job.id] = job

        def runner():
            try:
                job.log(f'{kind} started')
                job.result = fn(job)
                with job._lock:
                    if job.status == 'running':
                        job.status = 'done'
                job.log(f'{kind} finished')
            except JobCancelled:
                with job._lock:
                    job.status = 'cancelled'
                job.log(f'{kind} cancelled')
            except Exception as exc:  # pragma: no cover - defensive web surface
                with job._lock:
                    job.status = 'error'
                    job.error = str(exc)
                job.log(f'error: {exc}')

        thread = Thread(target=runner, daemon=True)
        job._thread = thread
        thread.start()
        return job

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        job.cancel()
        job.log('cancel requested')
        return True

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if not job:
            return {'id': job_id, 'status': 'missing', 'settings': {}, 'logs': [], 'downloads': [], 'error': 'job not found', 'result': None}
        return job.snapshot()

    def snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [job.snapshot() for job in sorted(jobs, key=lambda j: j.created_at, reverse=True)]

    def clear_recent(self) -> list[str]:
        with self._lock:
            removable = [job_id for job_id, job in self._jobs.items() if job.status != 'running']
            for job_id in removable:
                self._jobs.pop(job_id, None)
        return removable

    def wait(self, job_id: str, timeout: float | None = None) -> None:
        job = self.get(job_id)
        if job and job._thread:
            job._thread.join(timeout)
