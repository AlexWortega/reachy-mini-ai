"""Tests for background_jobs module."""

import time

import pytest

from reachy_mini_ai.background_jobs import BackgroundJobManager, JobStatus


@pytest.fixture
def job_manager(config):
    mgr = BackgroundJobManager(config)
    yield mgr
    mgr.shutdown()


def test_submit_and_complete(job_manager):
    job_id = job_manager.submit("test", lambda: "result!")
    # Wait for completion
    time.sleep(0.2)
    status = job_manager.get_status(job_id)
    assert status is not None
    assert status.status == JobStatus.COMPLETED
    assert status.result == "result!"


def test_submit_failing_job(job_manager):
    def failing():
        raise ValueError("boom")

    job_id = job_manager.submit("fail", failing)
    time.sleep(0.2)
    status = job_manager.get_status(job_id)
    assert status is not None
    assert status.status == JobStatus.FAILED
    assert "boom" in status.error


def test_list_jobs(job_manager):
    job_manager.submit("j1", lambda: "a")
    job_manager.submit("j2", lambda: "b")
    time.sleep(0.2)
    jobs = job_manager.list_jobs()
    assert len(jobs) == 2


def test_get_completed_results(job_manager):
    job_manager.submit("j1", lambda: "result1")
    job_manager.submit("j2", lambda: "result2")
    time.sleep(0.2)
    completed = job_manager.get_completed_results()
    assert len(completed) == 2


def test_cleanup_completed(job_manager):
    job_manager.submit("j1", lambda: "done")
    time.sleep(0.2)
    removed = job_manager.cleanup_completed()
    assert removed == 1
    assert len(job_manager.list_jobs()) == 0


def test_get_status_nonexistent(job_manager):
    assert job_manager.get_status("nonexistent") is None


def test_cancel_nonexistent(job_manager):
    assert job_manager.cancel("nonexistent") is False
