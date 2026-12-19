from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

from global_agent.paper_nbp import eur_fixes


class NbpTest(unittest.TestCase):
    @patch('global_agent.paper_nbp.urlopen')
    def test_calendar_and_cache(self, fetch):
        fetch.return_value.__enter__.return_value.read.return_value = json.dumps({
            'table': 'A', 'code': 'EUR', 'rates': [
                dict(no='001/A/NBP/2024', effectiveDate='2024-01-02', mid=4.3434)]
        }).encode()
        with TemporaryDirectory() as root:
            a = date(2024, 1, 2)
            args = Path(root), a, date(2024, 1, 3)
            for _ in range(2):
                self.assertEqual(eur_fixes(*args, [a])[a].published_on, a)
            with self.assertRaises(ValueError):
                eur_fixes(*args, [a, args[-1]])
            fetch.assert_called_once()


class CycleTest(unittest.TestCase):
    def setUp(self):
        from test_account_comparison import day, START, SOURCE, SELECTED
        from global_agent.account_paper import encode
        from datetime import timedelta
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.export = self.root / 'out'
        self.export.mkdir()
        self.bundle = self.root / 'bundle'
        self.today = START + timedelta(days=1)
        frame = day(0, ('PKOBP', 'SAP', 'VWCE', 'EUNA'), cash='3000')
        self.fix = frame.fx['EUR']
        self.data = json.loads(encode(dict(
            start=START, days=[frame], selected_on=SELECTED, nbp_days=[frame.prior_nbp_day],
            closed_calendar={str(START): []},
            benchmark=dict(name='Fixture', source=SOURCE, prior_close=100),
            evidence=dict(sessions=SOURCE, actions=SOURCE, prices=SOURCE, benchmark_pln_tr=SOURCE,
                          price_basis='raw', complete_through=START))))
        self.bundle.write_text(json.dumps(self.data))

    def run_cycle(self):
        from global_agent.paper_cycle import cycle
        with patch('global_agent.paper_cycle.eur_fixes', return_value={self.fix.published_on: self.fix}):
            cycle(self.root / 'private', self.export, self.bundle, self.today)

    def test_restart_and_missing_input(self):
        from global_agent.paper_panel import FILE, render_comparison
        self.run_cycle()
        path = self.export / FILE
        snapshot = path.read_bytes()
        with patch('global_agent.account_paper.compare_accounts', side_effect=AssertionError):
            self.run_cycle()
        self.assertEqual(snapshot, path.read_bytes())
        with patch('global_agent.paper_panel.datetime') as clock:
            clock.now.return_value.date.return_value = self.today
            self.assertEqual(render_comparison(self.export).count('<details>'), 20)
        self.bundle.write_text('{}')
        with self.assertRaises(KeyError):
            self.run_cycle()
        self.assertIn('wstrzymane', render_comparison(self.export))

    def test_conflict_and_invalid_source(self):
        self.run_cycle()
        self.data['days'][0]['benchmark_close'] = '101'
        self.bundle.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.run_cycle()
        self.data['evidence']['price_basis'] = 'adjusted'
        self.bundle.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, 'Unqualified'):
            self.run_cycle()


class WalkTest(unittest.TestCase):
    def test_test_period_cannot_change_selection(self):
        from test_account_comparison import day, BENCHMARK, SELECTED
        from global_agent.paper_walk import evaluate
        refs = ('PKOBP', 'SAP', 'VWCE', 'EUNA')
        tape = [day(i, refs, cash='3000' if not i else '0') for i in range(35)]
        cuts = [tape[23].day, tape[30].day]
        a = evaluate(tape, BENCHMARK, SELECTED, cuts)['folds']
        tape[-1] = day(34, refs, closing='20')
        b = evaluate(tape, BENCHMARK, SELECTED, cuts)['folds']
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[-1]['selected'], b[-1]['selected'])
        self.assertNotEqual(a[-1]['portfolios'], b[-1]['portfolios'])
        self.assertTrue(b[-1]['holdout'])
