import json,tempfile,unittest
from datetime import date
from decimal import Decimal as D
from pathlib import Path
import test_ike_cost_study as fixtures
from global_agent.ike_cost_study import simulate,allocation_drift,run,ALL_MODELS
from global_agent.ike_job import refresh

class IKEJobTests(unittest.TestCase):
    def test_threshold_uses_previous_close(self):
        ds=[date(2026,1,2),date(2026,1,5),date(2026,1,6)]
        data={'VWCE':{ds[0]:(D(500),D(500)),ds[1]:(D(500),D(1000)),ds[2]:(D(1000),D(1000))}}
        w={'VWCE':D('.4')}
        short=simulate({'VWCE':{d:data['VWCE'][d] for d in ds[:2]}},ds[:2],w,'threshold_5pp','base')
        full=simulate(data,ds,w,'threshold_5pp','base')
        self.assertEqual(short['rebalances'],0)
        self.assertEqual(full['rebalances'],1)
        self.assertLess(full['whole_units_held']['VWCE'],short['whole_units_held']['VWCE'])
        self.assertEqual(allocation_drift({'VWCE':4},D(600),{'VWCE':D(100)},w),D(0))
    def test_constant_price_no_churn(self):
        ds=[date(2026,1,2),date(2026,2,2),date(2026,4,1)]
        data={'VWCE':{d:(D(500),D(500)) for d in ds}}
        self.assertEqual(simulate(data,ds,{'VWCE':D('.4')},'threshold_5pp','base'),
                         simulate(data,ds,{'VWCE':D('.4')},'hold','base'))
    def test_private_export_and_failure(self):
        f=fixtures.IKECostStudyTests()
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            r=refresh(root,lambda:run(f.request,f.fx,fixtures.NOW,modes=ALL_MODELS))
            self.assertEqual(len(r['results']),80)
            self.assertTrue(r['local_only'])
            self.assertFalse(r['real_trading'])
            self.assertFalse(r['data_redistribution_verified'])
            self.assertEqual((root/'ike.json').stat().st_mode&0o777,0o600)
            def fail():raise RuntimeError('private fixture')
            r=refresh(root,fail,clock=lambda:fixtures.NOW)
            self.assertEqual(r['state'],'failed')
            self.assertNotIn('private fixture',(root/'ike.json').read_text())
            self.assertEqual(json.loads((root/'ike.json').read_text()),r)
