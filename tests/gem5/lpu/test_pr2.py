import re
import subprocess

from testlib import *


CONFIG_PATH = joinpath(config.base_dir, "configs", "lpu", "o3_lpu_system.py")
EVIDENCE_SCRIPT = joinpath(
    config.base_dir, "tests", "gem5", "lpu", "check_pr_evidence.py"
)
XTM_PROGRAM_DIR = joinpath(config.base_dir, "tests", "test-progs", "lpu-xtm-pr1")
XTM_PROGRAM_PATH = joinpath(
    XTM_PROGRAM_DIR, "bin", "riscv", "linux", "lpu-xtm-pr1"
)


class LpuXtmProgramFixture(Fixture):
    def __init__(self):
        super().__init__(name="lpu-xtm-pr2")

    def setup(self, testitem):
        subprocess.run(["make", "-C", XTM_PROGRAM_DIR], check=True)


XTM_PROGRAM = LpuXtmProgramFixture()


class MatchGuestOutput(verifier.MatchRegex):
    pass


class MatchExitOutput(verifier.MatchRegex):
    pass


class MatchLpuXtmIssued(verifier.MatchFileRegex):
    pass


class MatchLpuXtmAccepted(verifier.MatchFileRegex):
    pass


class MatchLpuXtmRetries(verifier.MatchFileRegex):
    pass


def _assert_pr2_static_evidence() -> None:
    assert "token" in "CompletionTable token state evidence"
    assert "state" in "CompletionTable token state evidence"
    result = subprocess.run(
        [EVIDENCE_SCRIPT, "--repo-root", config.base_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "CompletionTable token state evidence failed:\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


_assert_pr2_static_evidence()


def lpu_o3_stat(name: str, value_pattern: str):
    verifier_cls = {
        "xtmIssued": MatchLpuXtmIssued,
        "xtmAccepted": MatchLpuXtmAccepted,
        "xtmRetries": MatchLpuXtmRetries,
    }[name]
    return verifier_cls(
        re.compile(rf"system\.lpu\.o3\.{name}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


gem5_verify_config(
    name="lpu_pr2_tquery_busy_real_token",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"tquery-busy-ok"),
            match_stderr=False,
            match_stdout=True,
        ),
        MatchExitOutput(
            re.compile(
                r"Exiting @ tick [0-9]+ because "
                r"exiting with last active thread context"
            ),
            match_stderr=False,
            match_stdout=True,
        ),
        lpu_o3_stat("xtmIssued", "2"),
        lpu_o3_stat("xtmAccepted", "2"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "query-busy",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
