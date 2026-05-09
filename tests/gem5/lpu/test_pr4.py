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
        super().__init__(name="lpu-xtm-pr4")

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


class MatchLpuTAddrAllocAccepted(verifier.MatchFileRegex):
    pass


class MatchLpuTAddrFreeAccepted(verifier.MatchFileRegex):
    pass


def _assert_pr4_static_evidence() -> None:
    assert "state" in "TAddrTable allocator state evidence"
    assert "token" in "TAddr refcount token evidence"
    result = subprocess.run(
        [EVIDENCE_SCRIPT, "--repo-root", config.base_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "PR4 static evidence failed:\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


_assert_pr4_static_evidence()


def lpu_o3_stat(name: str, value_pattern: str):
    verifier_cls = {
        "xtmIssued": MatchLpuXtmIssued,
        "xtmAccepted": MatchLpuXtmAccepted,
    }[name]
    return verifier_cls(
        re.compile(rf"system\.lpu\.o3\.{name}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


def lpu_taddr_stat(name: str, value_pattern: str):
    stat_name = {
        "allocAccepted": "system.lpu.taddr.allocAccepted",
        "freeAccepted": "system.lpu.taddr.freeAccepted",
    }[name]
    verifier_cls = {
        "allocAccepted": MatchLpuTAddrAllocAccepted,
        "freeAccepted": MatchLpuTAddrFreeAccepted,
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


def _run_expected_taddr_panic(params, mode: str, unreachable: str, reason: str):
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
        mode,
        "--max-tick",
        "500000000",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    simout = _read_if_present(joinpath(tempdir, constants.gem5_simulation_stdout))
    simerr = _read_if_present(joinpath(tempdir, constants.gem5_simulation_stderr))
    combined = "\n".join((result.stdout, result.stderr, simout, simerr))

    if result.returncode == 0:
        raise AssertionError(f"{mode} unexpectedly exited cleanly")
    if unreachable in combined:
        raise AssertionError(f"{mode} guest continued past expected TAddr fault")
    if not re.search(rf"panic: Illegal instruction .*{reason}", combined,
                     re.DOTALL):
        raise AssertionError(f"missing expected TAddr panic text:\n{combined}")


def _run_expected_stale_tfree_panic(params) -> None:
    _run_expected_taddr_panic(
        params,
        "pr4-stale-tfree",
        "stale-tfree-unreachable",
        "XTM tfree TAddrTable accept failed",
    )


def _run_expected_malformed_talloc_panic(params) -> None:
    _run_expected_taddr_panic(
        params,
        "pr4-malformed-talloc",
        "malformed-talloc-unreachable",
        "XTM talloc TAddrTable accept failed",
    )


def pr4_config(name: str, mode: str, output: str, issued: str,
               accepted: str, allocs: str, frees: str):
    return gem5_verify_config(
        name=name,
        fixtures=(XTM_PROGRAM,),
        verifiers=(
            MatchGuestOutput(
                re.compile(output),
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
            lpu_o3_stat("xtmIssued", issued),
            lpu_o3_stat("xtmAccepted", accepted),
            lpu_taddr_stat("allocAccepted", allocs),
            lpu_taddr_stat("freeAccepted", frees),
        ),
        config=CONFIG_PATH,
        config_args=[
            "--binary",
            XTM_PROGRAM_PATH,
            "--binary-args",
            mode,
            "--max-tick",
            "500000000",
        ],
        valid_isas=(constants.riscv_tag,),
        valid_variants=(constants.opt_tag,),
        valid_hosts=constants.supported_hosts,
        length=constants.quick_tag,
    )


pr4_config(
    "lpu_pr4_taddr_alloc_free_lifecycle",
    "pr4-taddr-alloc-free-reuse",
    r"taddr-alloc-free-reuse-ok",
    "4",
    "4",
    "2",
    "2",
)

pr4_config(
    "lpu_pr4_taddr_class_tag_and_placement",
    "pr4-taddr-class-placement",
    r"taddr-class-placement-ok",
    "4",
    "4",
    "2",
    "2",
)

TestSuite(
    name="lpu_pr4_taddr_precise_faults",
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
            _run_expected_stale_tfree_panic,
            name="lpu_pr4_stale_tfree_precise_fault-riscv-x86_64-opt",
        ),
        TestFunction(
            _run_expected_malformed_talloc_panic,
            name="lpu_pr4_malformed_talloc_precise_fault-riscv-x86_64-opt",
        ),
    ),
)
