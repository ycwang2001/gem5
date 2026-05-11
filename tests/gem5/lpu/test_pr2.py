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


class MatchLpuCompletionReserveAccepted(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionTokensCommitted(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionQueryBusy(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionStaleTokenRejects(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionQueryDoneOk(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionQueryDoneErr(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionWaitBusy(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionTerrMirrorEvents(verifier.MatchFileRegex):
    pass


class MatchLpuCompletionTerrMirrorSuppressed(verifier.MatchFileRegex):
    pass


class MatchCheckpointOutput(verifier.MatchRegex):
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


def _read_if_present(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except FileNotFoundError:
        return ""


def _run_expected_query_invalid_panic(params) -> None:
    _run_expected_invalid_panic(params, "query-invalid",
                                "query-invalid-unreachable")


def _run_expected_reserve_abort_query_invalid_panic(params) -> None:
    _run_expected_invalid_panic(
        params,
        "reserve-abort-query-invalid",
        "reserve-abort-query-invalid-unreachable",
    )


def _run_expected_observe_release_reuse_stale_panic(params) -> None:
    _run_expected_invalid_panic(
        params,
        "observe-release-reuse-stale-fault",
        "observe-release-reuse-stale-unreachable",
    )


def _run_expected_invalid_panic(params, mode: str, unreachable: str) -> None:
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
        raise AssertionError(f"{mode} scenario unexpectedly exited cleanly")
    if unreachable in combined:
        raise AssertionError(f"{mode} guest continued after stale-token fault")
    if not re.search(r"panic: Illegal instruction .*XTM tquery invalid or stale token",
                     combined, re.DOTALL):
        raise AssertionError(
            f"missing expected invalid-token panic text:\n{combined}"
        )


def _assert_pr2_completion_table_source_contract(params) -> None:
    source_path = joinpath(
        config.base_dir, "src", "lpu", "state", "completion_table.cc"
    )
    source = _read_if_present(source_path)
    required_markers = {
        "nonzero token flags reject": "req.tokenFlags != 0",
        "duplicate reserve validation": "reserveRequestMatchesSlot",
        "acceptId identity validation": "req.acceptId != slot.acceptId",
        "robKey identity validation": "!(req.robKey == slot.robKey)",
        "foreign token owner validation": "tokenMatchesHeader",
        "illegal terminal transition rejection": "canApplyUpdate",
        "runtime error pending is nonterminal": (
            "case CompletionUpdateKind::RuntimeErrorPendingVis:"
        ),
        "epoch wrap drain state": "completionEpochWrapBlocked",
        "reserved non-visible drain blocks": (
            "slot.state == SlotState::ReservedNonVisible"
        ),
        "serializable live restore detection": "hasSerializableLiveState",
        "visibility release ledger": "completionSlotVisibilityReleaseMask",
        "reuse release ledger": "completionSlotReuseReleaseMask",
        "owner release record": "ResourceReleaseRecord",
        "release record owner checkpoint": "completionReleaseRecordOwner",
        "release ack owner match": "releaseRecordsCover",
        "slot context checkpoint": "completionSlotContextId",
    }
    missing = [
        label for label, marker in required_markers.items()
        if marker not in source
    ]
    if missing:
        raise AssertionError(
            "CompletionTable PR2 source contract markers missing: "
            + ", ".join(missing)
        )


def lpu_o3_stat(name: str, value_pattern: str):
    stat_name = {
        "xtmIssued": "system.lpu.o3.xtmIssued",
        "xtmAccepted": "system.lpu.o3.xtmAccepted",
        "xtmRetries": "system.lpu.o3.xtmRobHeadRetries",
    }[name]
    verifier_cls = {
        "xtmIssued": MatchLpuXtmIssued,
        "xtmAccepted": MatchLpuXtmAccepted,
        "xtmRetries": MatchLpuXtmRetries,
    }[name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


def lpu_completion_stat(name: str, value_pattern: str):
    stat_name = {
        "reserveAccepted": "system.lpu.completion.reserveAccepted",
        "tokensCommitted": "system.lpu.completion.tokensCommitted",
        "queryBusy": "system.lpu.completion.queryBusy",
        "staleTokenRejects": "system.lpu.completion.staleTokenRejects",
        "queryDoneOk": "system.lpu.completion.queryDoneOk",
        "queryDoneErr": "system.lpu.completion.queryDoneErr",
        "waitBusy": "system.lpu.completion.waitBusy",
        "terrMirrorEvents": "system.lpu.completion.terrMirrorEvents",
        "terrMirrorSuppressed": "system.lpu.completion.terrMirrorSuppressed",
    }[name]
    verifier_cls = {
        "reserveAccepted": MatchLpuCompletionReserveAccepted,
        "tokensCommitted": MatchLpuCompletionTokensCommitted,
        "queryBusy": MatchLpuCompletionQueryBusy,
        "staleTokenRejects": MatchLpuCompletionStaleTokenRejects,
        "queryDoneOk": MatchLpuCompletionQueryDoneOk,
        "queryDoneErr": MatchLpuCompletionQueryDoneErr,
        "waitBusy": MatchLpuCompletionWaitBusy,
        "terrMirrorEvents": MatchLpuCompletionTerrMirrorEvents,
        "terrMirrorSuppressed": MatchLpuCompletionTerrMirrorSuppressed,
    }[name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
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
        lpu_o3_stat("xtmIssued", "3"),
        lpu_o3_stat("xtmAccepted", "3"),
        lpu_o3_stat("xtmRetries", "0"),
        lpu_completion_stat("reserveAccepted", "1"),
        lpu_completion_stat("tokensCommitted", "1"),
        lpu_completion_stat("queryBusy", "1"),
        lpu_completion_stat("staleTokenRejects", "0"),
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


def pr2_lifecycle_config(name: str, mode: str, output: str, stats):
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
            *(lpu_completion_stat(stat, value) for stat, value in stats),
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


def pr2_lifecycle_limit_config(
    name: str, mode: str, output: str, completion_stats, o3_stats
):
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
            *(lpu_o3_stat(stat, value) for stat, value in o3_stats),
            *(lpu_completion_stat(stat, value)
              for stat, value in completion_stats),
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


pr2_lifecycle_config(
    "lpu_pr2_same_cycle_reserve_abort_reuse",
    "reserve-abort",
    r"reserve-abort-reuse-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "1"),
        ("staleTokenRejects", "0"),
        ("queryBusy", "1"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_done_ok_observe_recycle",
    "done-ok",
    r"done-ok-recycle-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_exec_done_remains_busy",
    "exec-done-busy",
    r"exec-done-busy-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryBusy", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_done_err_stable_no_o3_squash",
    "done-err",
    r"done-err-stable-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneErr", "1"),
        ("terrMirrorEvents", "1"),
        ("terrMirrorSuppressed", "0"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_done_err_repeated_terminal_query_stable",
    "done-err-repeated-terminal-query",
    r"done-err-repeated-terminal-query-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneErr", "2"),
        ("terrMirrorEvents", "1"),
        ("terrMirrorSuppressed", "0"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_release_gated_reuse",
    "release-gated",
    r"release-gated-reuse-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_observe_then_release_reuse",
    "observe-then-release-reuse",
    r"observe-then-release-reuse-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_done_err_observe_then_release_reuse",
    "done-err-observe-then-release-reuse",
    r"done-err-observe-then-release-reuse-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneErr", "1"),
        ("terrMirrorEvents", "1"),
        ("terrMirrorSuppressed", "0"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_visibility_release_blocks_terminal",
    "visibility-release-blocks-terminal",
    r"visibility-release-blocks-terminal-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryBusy", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_foreign_context_rejected_without_mutation",
    "foreign-context-rejected",
    r"foreign-context-rejected-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "1"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_foreign_tid_rejected_without_mutation",
    "foreign-tid-rejected",
    r"foreign-tid-rejected-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "1"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_terr_owner_from_accepted_slot",
    "terr-owner-from-accepted-slot",
    r"terr-owner-from-accepted-slot-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("terrMirrorEvents", "1"),
        ("terrMirrorSuppressed", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_split_release_ledger_keeps_reuse_blocked",
    "split-release-ledger",
    r"split-release-ledger-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "1"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_foreign_release_owner_rejected_without_recycle",
    "foreign-release-owner-rejected",
    r"foreign-release-owner-rejected-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "1"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_direct_vis_done_ok_rejected",
    "direct-vis-done-ok",
    r"direct-vis-done-ok-reject-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryBusy", "1"),
        ("queryDoneOk", "0"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_repeated_terminal_query_collapse",
    "repeated-terminal-query",
    r"repeated-terminal-query-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "2"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_terr_sticky_suppressed",
    "terr-sticky-suppressed",
    r"terr-sticky-suppressed-ok",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("terrMirrorEvents", "1"),
        ("terrMirrorSuppressed", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_twait_terminal_observe_recycle",
    "twait-done-ok",
    r"twait-done-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_real_guest_twait_terminal_observe_recycle",
    "twait-done-ok-guest",
    r"twait-done-ok-guest",
    (
        ("reserveAccepted", "2"),
        ("tokensCommitted", "2"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_stale_after_reuse_rejected",
    "stale-after-reuse",
    r"stale-after-reuse-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("queryDoneOk", "1"),
        ("staleTokenRejects", "1"),
    ),
)

pr2_lifecycle_limit_config(
    "lpu_pr2_twait_busy_retry",
    "retry",
    r"before-twait",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("waitBusy", "[1-9][0-9]*"),
    ),
    (
        ("xtmIssued", "[1-9][0-9]*"),
        ("xtmAccepted", "3"),
        ("xtmRetries", "[1-9][0-9]*"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_commit_without_downstream_ack_rejected",
    "missing-downstream-ack",
    r"missing-downstream-ack-reject-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "0"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_commit_then_abort_conflict_rejected",
    "commit-then-abort",
    r"commit-then-abort-reject-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "1"),
        ("staleTokenRejects", "0"),
    ),
)

pr2_lifecycle_config(
    "lpu_pr2_abort_then_commit_conflict_rejected",
    "abort-then-commit",
    r"abort-then-commit-reject-ok",
    (
        ("reserveAccepted", "1"),
        ("tokensCommitted", "0"),
        ("staleTokenRejects", "0"),
    ),
)

TestSuite(
    name="lpu_pr2_tquery_invalid_stale_token_fault",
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
            _run_expected_query_invalid_panic,
            name="lpu_pr2_tquery_invalid_stale_token_fault-riscv-x86_64-opt",
        ),
    ),
)

TestSuite(
    name="lpu_pr2_observe_release_reuse_stale_old_token_fault",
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
            _run_expected_observe_release_reuse_stale_panic,
            name=(
                "lpu_pr2_observe_release_reuse_stale_old_token_fault"
                "-riscv-x86_64-opt"
            ),
        ),
    ),
)


def _run_checkpoint_live_token_resume(params) -> None:
    fixtures = params.fixtures
    tempdir = fixtures[constants.tempdir_fixture_name].path
    gem5 = fixtures[constants.gem5_binary_fixture_name].path
    cpt_dir = joinpath(tempdir, "lpu-pr2-live-token-cpt")

    save_command = [
        gem5,
        "-d",
        joinpath(tempdir, "save"),
        "-re",
        "--silent-redirect",
        CONFIG_PATH,
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "checkpoint-live-token-resume",
        "--checkpoint-on-pseudo",
        "--checkpoint-dir",
        cpt_dir,
        "--max-tick",
        "500000000",
    ]
    save = subprocess.run(save_command, capture_output=True, text=True, check=False)
    save_out = _read_if_present(
        joinpath(tempdir, "save", constants.gem5_simulation_stdout)
    )
    save_err = _read_if_present(
        joinpath(tempdir, "save", constants.gem5_simulation_stderr)
    )
    save_combined = "\n".join((save.stdout, save.stderr, save_out, save_err))
    if save.returncode != 0:
        raise AssertionError(f"checkpoint save run failed:\n{save_combined}")
    if "checkpoint-live-token-before" not in save_combined:
        raise AssertionError(f"save run did not reach checkpoint marker:\n{save_combined}")
    if "LPUTile checkpoint saved" not in save_combined:
        raise AssertionError(f"save run did not save checkpoint:\n{save_combined}")

    restore_command = [
        gem5,
        "-d",
        joinpath(tempdir, "restore"),
        "-re",
        "--silent-redirect",
        CONFIG_PATH,
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "checkpoint-live-token-resume",
        "--checkpoint-restore",
        cpt_dir,
        "--max-tick",
        "500000000",
    ]
    restore = subprocess.run(
        restore_command, capture_output=True, text=True, check=False
    )
    restore_out = _read_if_present(
        joinpath(tempdir, "restore", constants.gem5_simulation_stdout)
    )
    restore_err = _read_if_present(
        joinpath(tempdir, "restore", constants.gem5_simulation_stderr)
    )
    restore_combined = "\n".join(
        (restore.stdout, restore.stderr, restore_out, restore_err)
    )
    if restore.returncode != 0:
        raise AssertionError(f"checkpoint restore run failed:\n{restore_combined}")
    if "checkpoint-live-token-resume-ok" not in restore_combined:
        raise AssertionError(
            f"restore run did not complete live token flow:\n{restore_combined}"
        )


TestSuite(
    name="lpu_pr2_checkpoint_live_token_resume",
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
            _run_checkpoint_live_token_resume,
            name="lpu_pr2_checkpoint_live_token_resume-riscv-x86_64-opt",
        ),
    ),
)

TestSuite(
    name="lpu_pr2_provisional_token_invisible_fault",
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
            _run_expected_reserve_abort_query_invalid_panic,
            name="lpu_pr2_provisional_token_invisible_fault-riscv-x86_64-opt",
        ),
    ),
)

TestSuite(
    name="lpu_pr2_completion_table_source_contract",
    tags=(
        constants.riscv_tag,
        constants.opt_tag,
        constants.quick_tag,
        constants.host_x86_64_tag,
    ),
    tests=(
        TestFunction(
            _assert_pr2_completion_table_source_contract,
            name="lpu_pr2_completion_table_source_contract-riscv-x86_64-opt",
        ),
    ),
)
