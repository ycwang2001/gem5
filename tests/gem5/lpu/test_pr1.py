#!/usr/bin/env python3

"""Static PR1 evidence for wrongpath, dependent, retry, syncfault, xtmAccepted,
xtmRetries, and exactly-once direct ROB-head behavior."""

import re
import subprocess
import sys
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[3]
CHECK_PR_EVIDENCE = REPO_ROOT / "tests" / "gem5" / "lpu" / "check_pr_evidence.py"
COMMIT_CC = REPO_ROOT / "src" / "cpu" / "o3" / "commit.cc"
IEW_CC = REPO_ROOT / "src" / "cpu" / "o3" / "iew.cc"
BRIDGE_CC = REPO_ROOT / "src" / "lpu" / "o3" / "LpuO3Bridge.cc"
SMOKE_INPUT = REPO_ROOT / "tests" / "gem5" / "lpu" / "input" / "xtm_custom0_smoke.S"


class Pr1StaticEvidenceTest(unittest.TestCase):
    def test_check_pr_evidence_passes(self):
        completed = subprocess.run(
            [sys.executable, str(CHECK_PR_EVIDENCE), "--repo-root", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=completed.stdout + completed.stderr,
        )

    def test_commit_xtm_path_keeps_retry_out_of_generic_nonspec_flow(self):
        text = COMMIT_CC.read_text(encoding="utf-8")
        xtm_block = re.search(
            r"dynamic_cast<const RiscvISA::XtmInst.*?\}\s*else\s*\{",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(xtm_block)
        self.assertNotIn("nonSpecSeqNum", xtm_block.group(0))
        self.assertIn("completeDirectNonSpec(head_inst, true)", text)
        self.assertIn("completeDirectNonSpec(head_inst, false)", text)
        self.assertRegex(
            text,
            re.compile(
                r"case lpu::XtmO3Result::RetryLater:.*?return false;",
                re.DOTALL,
            ),
        )

    def test_direct_finalize_helper_cleans_pending_state(self):
        text = IEW_CC.read_text(encoding="utf-8")
        for marker in (
            "instQueue.discardNonSpec",
            "inst->clearInIQ()",
            "instQueue.wakeDependents(inst)",
            "scoreboard->setReg",
        ):
            self.assertIn(marker, text)

    def test_bridge_stub_is_explicitly_nonfunctional(self):
        text = BRIDGE_CC.read_text(encoding="utf-8")
        self.assertIn("XTM PR1 scaffold requires downstream PR2+ LPU modules", text)
        self.assertNotIn("rdValue = 0", text)
        bridge_body = re.search(
            r"LpuO3Bridge::tryExecuteAtRobHead\(.*?\n\}",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(bridge_body)
        self.assertNotIn("return completed(", bridge_body.group(0))

    def test_custom0_smoke_input_covers_all_xtm_rows(self):
        text = SMOKE_INPUT.read_text(encoding="utf-8")
        self.assertGreaterEqual(text.count(".insn r 0x0b"), 10)
        for mnemonic in (
            "talloc",
            "tfree",
            "tfence.desc",
            "tquery",
            "twait",
            "tdma",
            "tcp",
            "tmma.launch",
            "tld",
            "tst",
        ):
            self.assertIn(mnemonic, text)


if __name__ == "__main__":
    unittest.main()
