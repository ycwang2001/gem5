import re
import subprocess

from testlib import *


CONFIG_PATH = joinpath(config.base_dir, "configs", "lpu", "o3_lpu_system.py")
XTM_PROGRAM_DIR = joinpath(config.base_dir, "tests", "test-progs", "lpu-xtm-pr1")
XTM_PROGRAM_PATH = joinpath(
    XTM_PROGRAM_DIR, "bin", "riscv", "linux", "lpu-xtm-pr1"
)


class LpuXtmProgramFixture(Fixture):
    def __init__(self):
        super().__init__(name="lpu-xtm-pr19")

    def setup(self, testitem):
        subprocess.run(["make", "-C", XTM_PROGRAM_DIR], check=True)


XTM_PROGRAM = LpuXtmProgramFixture()


class MatchGuestOutput(verifier.MatchRegex):
    pass


class MatchExitOutput(verifier.MatchRegex):
    pass


class MatchCompletionReserveAccepted(verifier.MatchFileRegex):
    pass


class MatchCompletionTokensCommitted(verifier.MatchFileRegex):
    pass


class MatchCompletionQueryDoneOk(verifier.MatchFileRegex):
    pass


class MatchCompletionQueryDoneErr(verifier.MatchFileRegex):
    pass


class MatchCompletionWaitBusy(verifier.MatchFileRegex):
    pass


class MatchM64IntervalSamples(verifier.MatchFileRegex):
    pass


class MatchM64IntervalMean(verifier.MatchFileRegex):
    pass


class MatchM64IntervalBucket64(verifier.MatchFileRegex):
    pass


class MatchM64SlipNone(verifier.MatchFileRegex):
    pass


class MatchM64SlipTmem(verifier.MatchFileRegex):
    pass


class MatchMmaMicrotilesIssued(verifier.MatchFileRegex):
    pass


class MatchMmaEngineAccepted(verifier.MatchFileRegex):
    pass


class MatchMmaEngineBackendCalls(verifier.MatchFileRegex):
    pass


class MatchMmaEngineDDrainBytes(verifier.MatchFileRegex):
    pass


class MatchMmaEngineAsyncFaults(verifier.MatchFileRegex):
    pass


class MatchSchedGrantClassMmaArray(verifier.MatchFileRegex):
    pass


class MatchSchedMmaArrayGrants(verifier.MatchFileRegex):
    pass


class MatchSchedDmaTcpLdstGrants(verifier.MatchFileRegex):
    pass


class MatchSmemDescriptorFetchBytes(verifier.MatchFileRegex):
    pass


class MatchSmemTfenceDescDrains(verifier.MatchFileRegex):
    pass


class MatchTmemReqAccepts(verifier.MatchFileRegex):
    pass


class MatchTmemMmaDDrainWriteBytes(verifier.MatchFileRegex):
    pass


class MatchTmemDDrainBytes(verifier.MatchFileRegex):
    pass


class MatchCpuCommitNonSpecStalls(verifier.MatchFileRegex):
    pass


class MatchCpuLsqFullEvents(verifier.MatchFileRegex):
    pass


def sim_stat(stat_name: str, value_pattern: str):
    verifier_cls = {
        "system.cpu.commit.commitNonSpecStalls": MatchCpuCommitNonSpecStalls,
        "system.cpu.iew.lsqFullEvents": MatchCpuLsqFullEvents,
        "system.lpu.completion.reserveAccepted": (
            MatchCompletionReserveAccepted
        ),
        "system.lpu.completion.tokensCommitted": (
            MatchCompletionTokensCommitted
        ),
        "system.lpu.completion.queryDoneOk": MatchCompletionQueryDoneOk,
        "system.lpu.completion.queryDoneErr": MatchCompletionQueryDoneErr,
        "system.lpu.completion.waitBusy": MatchCompletionWaitBusy,
        "system.lpu.mma.m64ActiveStartIntervalHist::samples": (
            MatchM64IntervalSamples
        ),
        "system.lpu.mma.m64ActiveStartIntervalHist::mean": (
            MatchM64IntervalMean
        ),
        "system.lpu.mma.m64ActiveStartIntervalHist::64-79": (
            MatchM64IntervalBucket64
        ),
        "system.lpu.mma.m64WindowSlipByReason::0": MatchM64SlipNone,
        "system.lpu.mma.m64WindowSlipByReason::2": MatchM64SlipTmem,
        "system.lpu.mma.microtilesIssued": MatchMmaMicrotilesIssued,
        "system.lpu.mma_engine.accepted": MatchMmaEngineAccepted,
        "system.lpu.mma_engine.backendCalls": MatchMmaEngineBackendCalls,
        "system.lpu.mma_engine.dDrainBytes": MatchMmaEngineDDrainBytes,
        "system.lpu.mma_engine.asyncFaults": MatchMmaEngineAsyncFaults,
        "system.lpu.sched.grantsByClass::MmaArray": (
            MatchSchedGrantClassMmaArray
        ),
        "system.lpu.sched.mmaArrayGrants": MatchSchedMmaArrayGrants,
        "system.lpu.sched.dmaTcpLdstGrants": MatchSchedDmaTcpLdstGrants,
        "system.lpu.smemLocal.descriptorFetchBytes": (
            MatchSmemDescriptorFetchBytes
        ),
        "system.lpu.smemLocal.tfenceDescDrains": MatchSmemTfenceDescDrains,
        "system.lpu.tmemLocal.reqAccepts": MatchTmemReqAccepts,
        "system.lpu.tmemLocal.bytesWrittenByClient::MmaDDrain": (
            MatchTmemMmaDDrainWriteBytes
        ),
        "system.lpu.tmemLocal.dDrainBytes": MatchTmemDDrainBytes,
    }[stat_name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


gem5_verify_config(
    name="lpu_pr19_m64_no_conflict_perf",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"pr19-m64-no-conflict-ok"),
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
        sim_stat("system.cpu.commit.commitNonSpecStalls", "[1-9][0-9]*"),
        sim_stat("system.cpu.iew.lsqFullEvents", "[1-9][0-9]*"),
        sim_stat("system.lpu.completion.reserveAccepted", "2"),
        sim_stat("system.lpu.completion.tokensCommitted", "2"),
        sim_stat("system.lpu.completion.queryDoneOk", "2"),
        sim_stat("system.lpu.completion.queryDoneErr", "0"),
        sim_stat("system.lpu.completion.waitBusy", "0"),
        sim_stat("system.lpu.mma.m64ActiveStartIntervalHist::samples", "1"),
        sim_stat("system.lpu.mma.m64ActiveStartIntervalHist::mean", "64"),
        sim_stat("system.lpu.mma.m64ActiveStartIntervalHist::64-79", "1"),
        sim_stat("system.lpu.mma.m64WindowSlipByReason::0", "2"),
        sim_stat("system.lpu.mma.m64WindowSlipByReason::2", "0"),
        sim_stat("system.lpu.mma.microtilesIssued", "128"),
        sim_stat("system.lpu.mma_engine.accepted", "2"),
        sim_stat("system.lpu.mma_engine.backendCalls", "128"),
        sim_stat("system.lpu.mma_engine.dDrainBytes", "32768"),
        sim_stat("system.lpu.mma_engine.asyncFaults", "0"),
        sim_stat("system.lpu.sched.grantsByClass::MmaArray", "2"),
        sim_stat("system.lpu.sched.mmaArrayGrants", "2"),
        sim_stat("system.lpu.sched.dmaTcpLdstGrants", "0"),
        sim_stat("system.lpu.smemLocal.descriptorFetchBytes", "128"),
        sim_stat("system.lpu.smemLocal.tfenceDescDrains", "2"),
        sim_stat("system.lpu.tmemLocal.reqAccepts", "128"),
        sim_stat(
            "system.lpu.tmemLocal.bytesWrittenByClient::MmaDDrain", "32768"
        ),
        sim_stat("system.lpu.tmemLocal.dDrainBytes", "32768"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "pr19-m64-no-conflict",
        "--max-tick",
        "1000000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
