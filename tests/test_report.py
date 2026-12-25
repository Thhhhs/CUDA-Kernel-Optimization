"""Exercise the legacy report CLI without local templates, GPU or CUDA."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BENCHMARKS = Path(__file__).resolve().parents[1] / 'benchmarks'


class ReportTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.out = Path(workspace.name) / 'benchmarks'
        self.out.mkdir()
        for script in BENCHMARKS.glob('*.py'):
            shutil.copyfile(script, self.out / script.name)

    def report(self, *args):
        subprocess.run([sys.executable, 'benchmarks/report.py', *args],
                       cwd=self.out.parent, check=True, stdout=subprocess.DEVNULL)

    def test_empty_workspace(self):
        self.report()
        for name in ('history.csv', 'hardware.csv'):
            with (self.out / name).open(encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f)
                self.assertIn('version', reader.fieldnames)
                self.assertEqual(list(reader), [])
        for name in ('history.md', 'hardware.md'):
            self.assertNotIn('USAGE.md', (self.out / name).read_text(encoding='utf-8'))
        self.assertFalse((self.out / 'README.md').exists())

    def test_first_import_and_rebuild(self):
        # Import one real V1 timing without copying the rest of run-03.
        source = BENCHMARKS / 'run-03/raw/gemm_benchmarks.csv'
        with source.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            row = next(r for r in reader if r['kernel'] == 'sgemm_native')
        with (self.out.parent / 'gemm_benchmarks.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerow(row)
        self.report('V1')
        notes = self.out / 'profiling.md'
        notes.write_text('My notes', encoding='utf-8')
        self.report()
        self.assertEqual(notes.read_text(encoding='utf-8'), 'My notes')
        with (self.out / 'history.csv').open(encoding='utf-8', newline='') as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['ms'], row['ms'])
        self.assertEqual(records[0]['version'], 'V1')


if __name__ == '__main__':
    unittest.main()
