import re
import subprocess

from gem5.fixture import TestProgram
from testlib import *


CONFIG_PATH = joinpath(config.base_dir, "configs", "lpu", "o3_lpu_system.py")
EVIDENCE_SCRIPT = joinpath(
    config.base_dir, "tests", "gem5", "lpu", "check_pr_evidence.py"
)
XTM_PROGRAM = TestProgram("lpu-xtm-pr1", "riscv", "linux", recompile=True)


def _assert_pr1_static_evidence() -> None:
    result = subprocess.run(
        [EVIDENCE_SCRIPT, "--repo-root", config.base_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            "PR1 static evidence failed:\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


_assert_pr1_static_evidence()


def lpu_o3_stat(name: str, value_pattern: str):
    return verifier.MatchFileRegex(
        re.compile(rf"system\.lpu\.o3\.{name}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


gem5_verify_config(
    name="lpu_pr1_o3_instantiate",
    verifiers=(
        verifier.MatchRegex(
            re.compile(r"LPUTile PR0 config instantiated"),
            match_stderr=False,
            match_stdout=True,
        ),
    ),
    fixtures=(),
    config=CONFIG_PATH,
    config_args=["--instantiate-only"],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="lpu_pr1_wrongpath_no_side_effect",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        verifier.MatchRegex(
            re.compile(r"wrongpath-ok"),
            match_stderr=False,
            match_stdout=True,
        ),
        verifier.MatchRegex(
            re.compile(
                r"Exiting @ tick [0-9]+ because "
                r"exiting with last active thread context"
            ),
            match_stderr=False,
            match_stdout=True,
        ),
        lpu_o3_stat("xtmIssued", "0"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM.path,
        "--binary-args",
        "wrongpath",
        "--max-tick",
        "50000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="lpu_pr1_talloc_writes_rd_once",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        verifier.MatchRegex(
            re.compile(r"talloc-dependent-ok"),
            match_stderr=False,
            match_stdout=True,
        ),
        verifier.MatchRegex(
            re.compile(
                r"Exiting @ tick [0-9]+ because "
                r"exiting with last active thread context"
            ),
            match_stderr=False,
            match_stdout=True,
        ),
        lpu_o3_stat("xtmIssued", "1"),
        lpu_o3_stat("xtmAccepted", "1"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM.path,
        "--binary-args",
        "dependent",
        "--max-tick",
        "50000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="lpu_pr1_retrylater_idempotent",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        verifier.MatchRegex(
            re.compile(r"before-twait"),
            match_stderr=False,
            match_stdout=True,
        ),
        verifier.MatchRegex(
            re.compile(r"Exiting @ tick [0-9]+ because simulate\(\) limit reached"),
            match_stderr=False,
            match_stdout=True,
        ),
        lpu_o3_stat("xtmIssued", "[1-9][0-9]*"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "[1-9][0-9]*"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM.path,
        "--binary-args",
        "retry",
        "--max-tick",
        "500000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="lpu_pr1_prelaunch_syncfault_no_token",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        verifier.MatchRegex(
            re.compile(
                r"(Illegal instruction|Illegal instruction encountered|"
                r"XTM instruction has nonzero reserved register field)"
            ),
            match_stderr=True,
            match_stdout=True,
        ),
        lpu_o3_stat("xtmIssued", "1"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM.path,
        "--binary-args",
        "syncfault",
        "--max-tick",
        "50000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
