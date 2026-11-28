from classificator_app.jobs import JobManager


def test_job_records_settings_logs_and_downloads():
    manager = JobManager()
    seen = {}

    def task(job):
        job.log('loaded classificator.xlsx')
        job.log_row(2, 5, 'generated description')
        job.add_download('result.xlsx', 'Final coded file')
        seen['settings'] = job.settings
        return {'ok': True}

    job = manager.start('generate', {'provider': 'api', 'model': 'demo', 'files': ['classificator.xlsx']}, task)
    manager.wait(job.id, timeout=2)
    snapshot = manager.snapshot(job.id)

    assert snapshot['status'] == 'done'
    assert seen['settings']['provider'] == 'api'
    assert snapshot['settings']['model'] == 'demo'
    assert snapshot['result'] == {'ok': True}
    assert any('loaded classificator.xlsx' in line for line in snapshot['logs'])
    assert any('row 2/5' in line for line in snapshot['logs'])
    assert snapshot['downloads'] == [{'name': 'result.xlsx', 'label': 'Final coded file'}]


def test_job_can_be_cancelled_while_running():
    manager = JobManager()

    def task(job):
        job.log('before cancel check')
        manager.cancel(job.id)
        assert job.cancelled()
        job.raise_if_cancelled()

    job = manager.start('suggest', {'provider': 'none'}, task)
    manager.wait(job.id, timeout=2)
    snapshot = manager.snapshot(job.id)

    assert snapshot['status'] == 'cancelled'
    assert any('cancelled' in line.lower() for line in snapshot['logs'])


def test_clear_removes_completed_recent_tasks_but_keeps_running():
    manager = JobManager()

    done = manager.start('suggest', {'provider': 'none'}, lambda job: 'ok')
    manager.wait(done.id, timeout=2)
    running = manager.start('generate', {'provider': 'none'}, lambda job: job._cancel.wait(0.2))

    removed = manager.clear_recent()

    assert done.id in removed
    assert manager.snapshot(done.id)['status'] == 'missing'
    assert manager.snapshot(running.id)['status'] == 'running'
    manager.cancel(running.id)
    manager.wait(running.id, timeout=1)
