import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ops import update_global_diagnostics as m

class GlobalDiagnosticsUpdateTests(unittest.TestCase):
    def test_activation_and_rollback(self):
        old='sha256:'+'b'*64
        new='sha256:'+'a'*64
        before={'accounts':[{'fills':33}],'global_paper':{'accounts':[{'fills':22}]}}
        for fail in (False,True):
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as t:
                root=Path(t)
                archive=root/'backup.tar.gz'
                recovery=root/'recovery.json'
                calls=[]
                active=[old]
                def command(args,**kw):
                    calls.append(args)
                    if args[:2]==['docker','tag'] and args[-1]==m.TAG:
                        active[0]=args[2]
                    if fail and args==m.NEW+m.UP and active[0]==new:
                        raise RuntimeError('fixture failure')
                def running(compose,version,minimum=0):
                    self.assertEqual(compose,m.NEW)
                    self.assertEqual(minimum,33)
                    return active[0],before
                with patch.object(m,'command',side_effect=command),patch.object(m,'running',side_effect=running),patch.object(m,'backup_file') as backup:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError,'previous image restored'):
                            m.activate(new,old,before,archive,'rollback',recovery)
                        self.assertEqual(active[0],old)
                    else:
                        r=m.activate(new,old,before,archive,'rollback',recovery)
                        self.assertEqual(r['global_fills'],22)
                        self.assertEqual(r['diagnostics_schema'],2)
                        self.assertEqual(active[0],new)
                    self.assertTrue(recovery.is_file())
                    backup.assert_called_once_with(archive,old)
                    self.assertIn(m.NEW+['stop','-t','60','agent'],calls)

    def test_reject_missing_overlay(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            (root/'.env').write_text('COMPOSE_FILE=compose.yaml:compose.diagnostics.yaml\n')
            with patch.object(m,'ROOT',root),patch.object(m,'command') as cmd:
                with self.assertRaises(ValueError):m.verify_config()
                cmd.assert_not_called()
