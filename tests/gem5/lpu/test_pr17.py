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
        super().__init__(name="lpu-xtm-pr17")

    def setup(self, testitem):
        subprocess.run(["make", "-C", XTM_PROGRAM_DIR], check=True)


XTM_PROGRAM = LpuXtmProgramFixture()


class MatchGuestOutput(verifier.MatchRegex):
    pass


class MatchExitOutput(verifier.MatchRegex):
    pass


class MatchMmaMicrotilesIssued(verifier.MatchFileRegex):
    pass


class MatchMmaEngineAccepted(verifier.MatchFileRegex):
    pass


class MatchMmaEngineBackendCalls(verifier.MatchFileRegex):
    pass


class MatchMmaEngineDDrainBytes(verifier.MatchFileRegex):
    pass


class MatchSchedMmaArrayGrants(verifier.MatchFileRegex):
    pass


class MatchSchedTcpIssueGrants(verifier.MatchFileRegex):
    pass


class MatchTcpAccepted(verifier.MatchFileRegex):
    pass


class MatchTcpT2SBytes(verifier.MatchFileRegex):
    pass


class MatchTmemTcpReadBytes(verifier.MatchFileRegex):
    pass


class MatchTmemProtectionRejects(verifier.MatchFileRegex):
    pass


class MatchSmemTcpWriteBytes(verifier.MatchFileRegex):
    pass


class MatchSmemDescriptorFetchBytes(verifier.MatchFileRegex):
    pass


class MatchSmemTfenceDescDrains(verifier.MatchFileRegex):
    pass


def lpu_stat(stat_name: str, value_pattern: str):
    verifier_cls = {
        "system.lpu.mma.microtilesIssued": MatchMmaMicrotilesIssued,
        "system.lpu.mma_engine.accepted": MatchMmaEngineAccepted,
        "system.lpu.mma_engine.backendCalls": MatchMmaEngineBackendCalls,
        "system.lpu.mma_engine.dDrainBytes": MatchMmaEngineDDrainBytes,
        "system.lpu.sched.mmaArrayGrants": MatchSchedMmaArrayGrants,
        "system.lpu.sched.grantsByClass::TcpIssue": MatchSchedTcpIssueGrants,
        "system.lpu.tcpLocal.accepted": MatchTcpAccepted,
        "system.lpu.tcpLocal.t2sBytes": MatchTcpT2SBytes,
        "system.lpu.tmemLocal.bytesReadByClient::TcpEngine": (
            MatchTmemTcpReadBytes
        ),
        "system.lpu.tmemLocal.reqRejectsByReason::ProtectionFault": (
            MatchTmemProtectionRejects
        ),
        "system.lpu.smemLocal.bytesWrittenByClient::TcpEngine": (
            MatchSmemTcpWriteBytes
        ),
        "system.lpu.smemLocal.descriptorFetchBytes": (
            MatchSmemDescriptorFetchBytes
        ),
        "system.lpu.smemLocal.tfenceDescDrains": MatchSmemTfenceDescDrains,
    }[stat_name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


gem5_verify_config(
    name="lpu_pr17_m64_gemm_workload",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"pr17-m64-gemm-ok"),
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
        lpu_stat("system.lpu.mma.microtilesIssued", "64"),
        lpu_stat("system.lpu.mma_engine.accepted", "1"),
        lpu_stat("system.lpu.mma_engine.backendCalls", "64"),
        lpu_stat("system.lpu.mma_engine.dDrainBytes", "16384"),
        lpu_stat("system.lpu.sched.mmaArrayGrants", "[1-9][0-9]*"),
        lpu_stat("system.lpu.sched.grantsByClass::TcpIssue", "64"),
        lpu_stat("system.lpu.tcpLocal.accepted", "64"),
        lpu_stat("system.lpu.tcpLocal.t2sBytes", "16384"),
        lpu_stat("system.lpu.tmemLocal.bytesReadByClient::TcpEngine", "16384"),
        lpu_stat("system.lpu.tmemLocal.reqRejectsByReason::ProtectionFault", "0"),
        lpu_stat("system.lpu.smemLocal.bytesWrittenByClient::TcpEngine", "16384"),
        lpu_stat("system.lpu.smemLocal.descriptorFetchBytes", "2112"),
        lpu_stat("system.lpu.smemLocal.tfenceDescDrains", "65"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "pr17-m64-gemm",
        "--max-tick",
        "1000000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
