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
