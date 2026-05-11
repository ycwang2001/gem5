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
        super().__init__(name="lpu-xtm-pr1")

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


class MatchLpuXtmSquashed(verifier.MatchFileRegex):
    pass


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
    stat_name = {
        "xtmIssued": "system.lpu.o3.xtmIssued",
        "xtmAccepted": "system.lpu.o3.xtmAccepted",
        "xtmRetries": "system.lpu.o3.xtmRobHeadRetries",
        "xtmSquashed": "system.lpu.o3.xtmSquashedBeforeAccept",
    }[name]
    verifier_cls = {
        "xtmIssued": MatchLpuXtmIssued,
        "xtmAccepted": MatchLpuXtmAccepted,
        "xtmRetries": MatchLpuXtmRetries,
        "xtmSquashed": MatchLpuXtmSquashed,
    }[name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


def _read_if_present(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except FileNotFoundError:
        return ""


def _run_expected_syncfault_panic(params) -> None:
    fixtures = params.fixtures
    tempdir = fixtures[constants.tempdir_fixture_name].path
    gem5 = fixtures[constants.gem5_binary_fixture_name].path

    command = [
        gem5,
        "-d",
        tempdir,
        "-re",
        "--silent-redirect",
        CONFIG_PATH,
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "syncfault",
        "--max-tick",
        "500000000",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    simout = _read_if_present(joinpath(tempdir, constants.gem5_simulation_stdout))
    simerr = _read_if_present(joinpath(tempdir, constants.gem5_simulation_stderr))
    combined = "\n".join((result.stdout, result.stderr, simout, simerr))

    if result.returncode == 0:
        raise AssertionError("syncfault scenario unexpectedly exited cleanly")
    if "syncfault-unreachable" in combined:
        raise AssertionError("syncfault guest continued after the XTM fault")
    if not re.search(
        r"panic: Illegal instruction .*XTM instruction has nonzero "
        r"reserved register field",
        combined,
        re.DOTALL,
    ):
        raise AssertionError(f"missing expected syncfault panic text:\n{combined}")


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
    name="wrong_path_tmma_launch_no_token",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"wrongpath-tmma-launch-ok"),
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
        lpu_o3_stat("xtmIssued", "0"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
        lpu_o3_stat("xtmSquashed", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "wrongpath-tmma-launch",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="wrong_path_tdma_no_queue_entry",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"wrongpath-tdma-ok"),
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
        lpu_o3_stat("xtmIssued", "0"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
        lpu_o3_stat("xtmSquashed", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "wrongpath-tdma",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="wrong_path_tfree_no_release",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"wrongpath-tfree-ok"),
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
        lpu_o3_stat("xtmIssued", "0"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
        lpu_o3_stat("xtmSquashed", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "wrongpath-tfree",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="wrong_path_tfence_desc_no_epoch_bump",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"wrongpath-tfence-desc-ok"),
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
        lpu_o3_stat("xtmIssued", "0"),
        lpu_o3_stat("xtmAccepted", "0"),
        lpu_o3_stat("xtmRetries", "0"),
        lpu_o3_stat("xtmSquashed", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "wrongpath-tfence-desc",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="accepted_launch_survives_younger_squash",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"accepted-launch-younger-squash-ok"),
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
        lpu_o3_stat("xtmSquashed", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "accepted-launch-younger-squash",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="accepted_talloc_survives_younger_squash",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"accepted-talloc-younger-squash-ok"),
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
        lpu_o3_stat("xtmIssued", "1"),
        lpu_o3_stat("xtmAccepted", "1"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "accepted-talloc-younger-squash",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

gem5_verify_config(
    name="accepted_tfence_desc_survives_younger_squash",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"accepted-tfence-younger-squash-ok"),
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
        lpu_o3_stat("xtmIssued", "1"),
        lpu_o3_stat("xtmAccepted", "1"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "accepted-younger-squash",
        "--max-tick",
        "500000000",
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
        MatchGuestOutput(
            re.compile(r"talloc-dependent-ok"),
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
        lpu_o3_stat("xtmIssued", "1"),
        lpu_o3_stat("xtmAccepted", "1"),
        lpu_o3_stat("xtmRetries", "0"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "dependent",
        "--max-tick",
        "500000000",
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
        MatchGuestOutput(
            re.compile(r"before-twait"),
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
        lpu_o3_stat("xtmIssued", "[1-9][0-9]*"),
        lpu_o3_stat("xtmAccepted", "3"),
        lpu_o3_stat("xtmRetries", "[1-9][0-9]*"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "retry",
        "--max-tick",
        "500000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)

TestSuite(
    name="lpu_pr1_prelaunch_syncfault_no_token",
    fixtures=(
        XTM_PROGRAM,
        Gem5Fixture(constants.riscv_tag, constants.opt_tag),
        TempdirFixture(),
    ),
    tags=(
        constants.riscv_tag,
        constants.opt_tag,
        constants.quick_tag,
        constants.host_x86_64_tag,
    ),
    tests=(
        TestFunction(
            _run_expected_syncfault_panic,
            name="lpu_pr1_prelaunch_syncfault_no_token-riscv-x86_64-opt",
        ),
    ),
)
