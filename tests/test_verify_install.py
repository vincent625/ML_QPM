import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import verify_install


class VerifyInstall(unittest.TestCase):
    def test_missing_banks_and_wrong_pair(self):
        with tempfile.TemporaryDirectory() as root, redirect_stderr(io.StringIO()) as err:
            args = ["--banks", root]
            with self.assertRaises(SystemExit):
                verify_install.main(args)
            self.assertIn("with-banks.zip", err.getvalue())
            for name in ("QPM_Bank", "CSA_Bank"):
                folder = Path(root) / name
                folder.mkdir()
                (folder / "manifest.json").write_text(json.dumps({
                    "eligible_waveforms": 45, "waveform_reference_runs": 4, "nominal_models": 2}))
            ref = SimpleNamespace(digest="old", good={"a","b","c","d","e"})
            with patch.object(verify_install, "open_banks", return_value=ref):
                with self.assertRaises(SystemExit):
                    verify_install.main(args)
                ref.digest = verify_install.COMPACT_SHA256
                with redirect_stdout(io.StringIO()) as out:
                    verify_install.main(args)
                self.assertIn("45 reference waveforms", out.getvalue())
                self.assertIn("5 qualified", out.getvalue())
