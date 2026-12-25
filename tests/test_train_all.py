
"""Standard-library checks for README discovery and GPU queue scheduling."""
import contextlib
import io
import json
from pathlib import Path
import sys
import uuid
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_all as scheduler


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = scheduler.read_catalog(scheduler.ROOT / 'README.md')

    def job(self, label, delay=0.02, code=0):
        script = (
            'import os,time,sys; '
            'print(os.environ["CUDA_VISIBLE_DEVICES"],flush=True); '
            f'time.sleep({delay}); sys.exit({code})'
        )
        return dict(model='Smoke', dataset=label,
                    argv=['python', '-c', script], status='pending')

    def execute(self, jobs, gpus, fail_fast=False, python=None):
        path = scheduler.ROOT / "runs/scheduler-tests" / uuid.uuid4().hex
        with contextlib.redirect_stdout(io.StringIO()):
            code = scheduler.run_queue(jobs, gpus, python or sys.executable, path, fail_fast)
        summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
        logs = [Path(job['log']).read_text(encoding='utf-8') for job in jobs if 'log' in job]
        return code, summary, logs

    def test_readme_commands(self):
        self.assertEqual(len(self.catalog), 9)
        self.assertEqual(sum(map(len, self.catalog.values())), 108)
        argv = self.catalog['AGCRN']['PEMS08']
        self.assertIn("os.chdir('agcrn/model')", argv[2])
        self.assertEqual(scheduler.resolve(['graph-wavenet,stid'], self.catalog, 'model'), ['GWNet', 'STID'])
        jobs, skipped = scheduler.build_jobs(self.catalog, ['STGODE', 'STID'], ['Weather', 'PEMS04'])
        self.assertEqual(len(jobs), 3)
        self.assertEqual(skipped, ['STGODE/Weather'])
        with self.assertRaises(ValueError):
            scheduler.build_jobs(self.catalog, ['STGODE'], ['Weather'], True)

    def test_gpu_routing(self):
        for model, datasets in self.catalog.items():
            job = dict(model=model, argv=next(iter(datasets.values())))
            command, env = scheduler.prepare_command(job, '3', sys.executable)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '3')
            self.assertEqual(command[:2], [sys.executable, '-u'])
            if model in {'HimNet', 'STAEformer'}:
                self.assertEqual(scheduler.option(command, '-g'), '3')
            elif model in {'STID', 'DFDGCN'}:
                self.assertEqual(scheduler.option(command, '--gpus'), '3')
            elif model == 'STGODE':
                self.assertEqual(scheduler.option(command, '--num-gpu'), '0')
            elif model in {'AGCRN', 'GWNet', 'ST-Norm'}:
                self.assertEqual(scheduler.option(command, '--device'), 'cuda:0')

    def test_single_gpu_is_serial(self):
        jobs = [self.job(str(i)) for i in range(3)]
        code, summary, logs = self.execute(jobs, ['2'])
        self.assertEqual(code, 0)
        self.assertTrue(all(log.strip() == '2' for log in logs))
        self.assertTrue(all(j['status'] == 'success' for j in summary['jobs']))
        for previous, following in zip(jobs, jobs[1:]):
            self.assertLessEqual(previous['ended_at'], following['started_at'])

    def test_two_gpus_refill_without_waiting_for_slow_job(self):
        jobs = [self.job('slow', 1.5), self.job('fast'), self.job('next')]
        code, _, logs = self.execute(jobs, ['0', '1'])
        self.assertEqual(code, 0)
        self.assertEqual([j['gpu'] for j in jobs], ['0', '1', '1'])
        self.assertLess(jobs[2]['started_at'], jobs[0]['ended_at'])
        self.assertEqual([log.strip() for log in logs], ['0', '1', '1'])

    def test_failure_continues_by_default(self):
        jobs = [self.job('bad', code=7), self.job('good')]
        code, _, _ = self.execute(jobs, ['0'])
        self.assertEqual(code, 1)
        self.assertEqual([j['status'] for j in jobs], ['failed', 'success'])
        self.assertEqual(jobs[0]['returncode'], 7)

    def test_fail_fast_allows_running_job_to_finish(self):
        jobs = [self.job('bad', code=2), self.job('running', 0.7), self.job('pending')]
        code, _, _ = self.execute(jobs, ['0', '1'], True)
        self.assertEqual(code, 1)
        self.assertEqual([j['status'] for j in jobs], ['failed', 'success', 'skipped_after_failure'])

    def test_start_failure_is_recorded(self):
        jobs = [self.job('bad')]
        code, _, _ = self.execute(jobs, ['0'], python='missing-training-python-executable')
        self.assertEqual(code, 1)
        self.assertEqual(jobs[0]['returncode'], -1)
        self.assertIn('error', jobs[0])

    def test_interrupt_cancels_running_and_pending_jobs(self):
        jobs = [self.job('running', 20), self.job('pending')]
        with patch.object(scheduler.time, 'sleep', side_effect=KeyboardInterrupt):
            code, _, _ = self.execute(jobs, ['0'])
        self.assertEqual(code, 130)
        self.assertEqual([job['status'] for job in jobs], ['cancelled', 'cancelled'])
        self.assertIsNotNone(jobs[0]['returncode'])

    def test_dry_run_and_argument_errors(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(scheduler.main(['--models', 'all', '--datasets', 'PEMS08', '--dry-run']), 0)
            for extra in [['--gpus', '0', '0'], ['--gpus', '-1'], ['--models', 'typo']]:
                with self.assertRaises(SystemExit) as error:
                    scheduler.main(['--models', 'STID', '--datasets', 'PEMS08', '--dry-run'] + extra)
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
