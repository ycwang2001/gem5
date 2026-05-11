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
        super().__init__(name="lpu-xtm-pr18")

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


class MatchDmaBytesDir0(verifier.MatchFileRegex):
    pass


class MatchDmaBytesDir1(verifier.MatchFileRegex):
    pass


class MatchDmaGmemRetries(verifier.MatchFileRegex):
    pass


class MatchDmaAccepted(verifier.MatchFileRegex):
    pass


class MatchDmaG2SBytes(verifier.MatchFileRegex):
    pass


class MatchDmaS2GBytes(verifier.MatchFileRegex):
    pass


class MatchDmaGmemPacketsIssued(verifier.MatchFileRegex):
    pass


class MatchDmaGmemSendBlocked(verifier.MatchFileRegex):
    pass


class MatchDmaRecvReqRetry(verifier.MatchFileRegex):
    pass


class MatchLdstBytesDir0(verifier.MatchFileRegex):
    pass


class MatchLdstBytesDir1(verifier.MatchFileRegex):
    pass


class MatchLdstTldAccepted(verifier.MatchFileRegex):
    pass


class MatchLdstTstAccepted(verifier.MatchFileRegex):
    pass


class MatchLdstTldBytes(verifier.MatchFileRegex):
    pass


class MatchLdstTstBytes(verifier.MatchFileRegex):
    pass


class MatchLdstVrfReadBytes(verifier.MatchFileRegex):
    pass


class MatchLdstVrfWriteBytes(verifier.MatchFileRegex):
    pass


class MatchLdstAsyncFaults(verifier.MatchFileRegex):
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


class MatchReggroupTensorAcquireAccepted(verifier.MatchFileRegex):
    pass


class MatchReggroupSourceCaptureMarked(verifier.MatchFileRegex):
    pass


class MatchReggroupLdstVisDoneRelease(verifier.MatchFileRegex):
    pass


class MatchSchedGrantClassMmaArray(verifier.MatchFileRegex):
    pass


class MatchSchedMmaArrayGrants(verifier.MatchFileRegex):
    pass


class MatchSchedDmaIssueGrants(verifier.MatchFileRegex):
    pass


class MatchSchedTcpIssueGrants(verifier.MatchFileRegex):
    pass


class MatchSchedLdstIssueGrants(verifier.MatchFileRegex):
    pass


class MatchSchedDmaTcpLdstGrants(verifier.MatchFileRegex):
    pass


class MatchSmemDescriptorFetchBytes(verifier.MatchFileRegex):
    pass


class MatchSmemTfenceDescDrains(verifier.MatchFileRegex):
    pass


class MatchTcpAccepted(verifier.MatchFileRegex):
    pass


class MatchTcpS2TBytes(verifier.MatchFileRegex):
    pass


class MatchTcpT2SBytes(verifier.MatchFileRegex):
    pass


class MatchTmemReqAccepts(verifier.MatchFileRegex):
    pass


class MatchTmemTcpReadBytes(verifier.MatchFileRegex):
    pass


class MatchTmemLdstReadBytes(verifier.MatchFileRegex):
    pass


class MatchTmemTcpWriteBytes(verifier.MatchFileRegex):
    pass


class MatchTmemLdstWriteBytes(verifier.MatchFileRegex):
    pass


class MatchTmemMmaDDrainWriteBytes(verifier.MatchFileRegex):
    pass


class MatchTmemDDrainBytes(verifier.MatchFileRegex):
    pass


def lpu_stat(stat_name: str, value_pattern: str):
    verifier_cls = {
        "system.lpu.completion.reserveAccepted": (
            MatchCompletionReserveAccepted
        ),
        "system.lpu.completion.tokensCommitted": (
            MatchCompletionTokensCommitted
        ),
        "system.lpu.completion.queryDoneOk": MatchCompletionQueryDoneOk,
        "system.lpu.completion.queryDoneErr": MatchCompletionQueryDoneErr,
        "system.lpu.dma.bytesByDirection::dir0": MatchDmaBytesDir0,
        "system.lpu.dma.bytesByDirection::dir1": MatchDmaBytesDir1,
        "system.lpu.dma.gmemRetries": MatchDmaGmemRetries,
        "system.lpu.dmaLocal.accepted": MatchDmaAccepted,
        "system.lpu.dmaLocal.g2sBytes": MatchDmaG2SBytes,
        "system.lpu.dmaLocal.s2gBytes": MatchDmaS2GBytes,
        "system.lpu.dmaLocal.gmemPacketsIssued": (
            MatchDmaGmemPacketsIssued
        ),
        "system.lpu.dmaLocal.gmemSendBlocked": MatchDmaGmemSendBlocked,
        "system.lpu.dmaLocal.recvReqRetry": MatchDmaRecvReqRetry,
        "system.lpu.ldst.bytesByDirection::dir0": MatchLdstBytesDir0,
        "system.lpu.ldst.bytesByDirection::dir1": MatchLdstBytesDir1,
        "system.lpu.ldstLocal.acceptedByDir::tld": MatchLdstTldAccepted,
        "system.lpu.ldstLocal.acceptedByDir::tst": MatchLdstTstAccepted,
        "system.lpu.ldstLocal.tldBytes": MatchLdstTldBytes,
        "system.lpu.ldstLocal.tstBytes": MatchLdstTstBytes,
        "system.lpu.ldstLocal.vrfReadBytes": MatchLdstVrfReadBytes,
        "system.lpu.ldstLocal.vrfWriteBytes": MatchLdstVrfWriteBytes,
        "system.lpu.ldstLocal.asyncFaults": MatchLdstAsyncFaults,
        "system.lpu.mma.microtilesIssued": MatchMmaMicrotilesIssued,
        "system.lpu.mma_engine.accepted": MatchMmaEngineAccepted,
        "system.lpu.mma_engine.backendCalls": MatchMmaEngineBackendCalls,
        "system.lpu.mma_engine.dDrainBytes": MatchMmaEngineDDrainBytes,
        "system.lpu.mma_engine.asyncFaults": MatchMmaEngineAsyncFaults,
        "system.lpu.reggroupLocal.tensorAcquireAccepted": (
            MatchReggroupTensorAcquireAccepted
        ),
        "system.lpu.reggroupLocal.sourceCaptureMarked": (
            MatchReggroupSourceCaptureMarked
        ),
        "system.lpu.reggroupLocal.ldstVisDoneRelease": (
            MatchReggroupLdstVisDoneRelease
        ),
        "system.lpu.sched.grantsByClass::MmaArray": (
            MatchSchedGrantClassMmaArray
        ),
        "system.lpu.sched.grantsByClass::DmaIssue": (
            MatchSchedDmaIssueGrants
        ),
        "system.lpu.sched.grantsByClass::TcpIssue": (
            MatchSchedTcpIssueGrants
        ),
        "system.lpu.sched.grantsByClass::LdstIssue": (
            MatchSchedLdstIssueGrants
        ),
        "system.lpu.sched.mmaArrayGrants": MatchSchedMmaArrayGrants,
        "system.lpu.sched.dmaTcpLdstGrants": MatchSchedDmaTcpLdstGrants,
        "system.lpu.smemLocal.descriptorFetchBytes": (
            MatchSmemDescriptorFetchBytes
        ),
        "system.lpu.smemLocal.tfenceDescDrains": MatchSmemTfenceDescDrains,
        "system.lpu.tcpLocal.accepted": MatchTcpAccepted,
        "system.lpu.tcpLocal.s2tBytes": MatchTcpS2TBytes,
        "system.lpu.tcpLocal.t2sBytes": MatchTcpT2SBytes,
        "system.lpu.tmemLocal.reqAccepts": MatchTmemReqAccepts,
        "system.lpu.tmemLocal.bytesReadByClient::TcpEngine": (
            MatchTmemTcpReadBytes
        ),
        "system.lpu.tmemLocal.bytesReadByClient::LdstEngine": (
            MatchTmemLdstReadBytes
        ),
        "system.lpu.tmemLocal.bytesWrittenByClient::TcpEngine": (
            MatchTmemTcpWriteBytes
        ),
        "system.lpu.tmemLocal.bytesWrittenByClient::LdstEngine": (
            MatchTmemLdstWriteBytes
        ),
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
    name="lpu_pr18_flash_attention_workload",
    fixtures=(XTM_PROGRAM,),
    verifiers=(
        MatchGuestOutput(
            re.compile(r"pr18-flash-attn-ok"),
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
        lpu_stat("system.lpu.completion.reserveAccepted", "56"),
        lpu_stat("system.lpu.completion.tokensCommitted", "56"),
        lpu_stat("system.lpu.completion.queryDoneOk", "56"),
        lpu_stat("system.lpu.completion.queryDoneErr", "0"),
        lpu_stat("system.lpu.dma.bytesByDirection::dir0", "512"),
        lpu_stat("system.lpu.dma.bytesByDirection::dir1", "512"),
        lpu_stat("system.lpu.dma.gmemRetries", "4"),
        lpu_stat("system.lpu.dmaLocal.accepted", "2"),
        lpu_stat("system.lpu.dmaLocal.g2sBytes", "512"),
        lpu_stat("system.lpu.dmaLocal.s2gBytes", "512"),
        lpu_stat("system.lpu.dmaLocal.gmemPacketsIssued", "4"),
        lpu_stat("system.lpu.dmaLocal.gmemSendBlocked", "2"),
        lpu_stat("system.lpu.dmaLocal.recvReqRetry", "2"),
        lpu_stat("system.lpu.ldst.bytesByDirection::dir0", "32"),
        lpu_stat("system.lpu.ldst.bytesByDirection::dir1", "32"),
        lpu_stat("system.lpu.ldstLocal.acceptedByDir::tld", "1"),
        lpu_stat("system.lpu.ldstLocal.acceptedByDir::tst", "1"),
        lpu_stat("system.lpu.ldstLocal.tldBytes", "32"),
        lpu_stat("system.lpu.ldstLocal.tstBytes", "32"),
        lpu_stat("system.lpu.ldstLocal.vrfReadBytes", "256"),
        lpu_stat("system.lpu.ldstLocal.vrfWriteBytes", "256"),
        lpu_stat("system.lpu.ldstLocal.asyncFaults", "0"),
        lpu_stat("system.lpu.mma.microtilesIssued", "160"),
        lpu_stat("system.lpu.mma_engine.accepted", "2"),
        lpu_stat("system.lpu.mma_engine.backendCalls", "160"),
        lpu_stat("system.lpu.mma_engine.dDrainBytes", "12288"),
        lpu_stat("system.lpu.mma_engine.asyncFaults", "0"),
        lpu_stat("system.lpu.reggroupLocal.tensorAcquireAccepted", "2"),
        lpu_stat("system.lpu.reggroupLocal.sourceCaptureMarked", "1"),
        lpu_stat("system.lpu.reggroupLocal.ldstVisDoneRelease", "2"),
        lpu_stat("system.lpu.sched.grantsByClass::MmaArray", "2"),
        lpu_stat("system.lpu.sched.grantsByClass::DmaIssue", "2"),
        lpu_stat("system.lpu.sched.grantsByClass::TcpIssue", "50"),
        lpu_stat("system.lpu.sched.grantsByClass::LdstIssue", "2"),
        lpu_stat("system.lpu.sched.mmaArrayGrants", "2"),
        lpu_stat("system.lpu.sched.dmaTcpLdstGrants", "54"),
        lpu_stat("system.lpu.smemLocal.descriptorFetchBytes", "1856"),
        lpu_stat("system.lpu.smemLocal.tfenceDescDrains", "56"),
        lpu_stat("system.lpu.tcpLocal.accepted", "50"),
        lpu_stat("system.lpu.tcpLocal.s2tBytes", "32"),
        lpu_stat("system.lpu.tcpLocal.t2sBytes", "12320"),
        lpu_stat("system.lpu.tmemLocal.reqAccepts", "100"),
        lpu_stat(
            "system.lpu.tmemLocal.bytesReadByClient::TcpEngine", "12320"
        ),
        lpu_stat("system.lpu.tmemLocal.bytesReadByClient::LdstEngine", "32"),
        lpu_stat("system.lpu.tmemLocal.bytesWrittenByClient::TcpEngine", "32"),
        lpu_stat("system.lpu.tmemLocal.bytesWrittenByClient::LdstEngine", "32"),
        lpu_stat(
            "system.lpu.tmemLocal.bytesWrittenByClient::MmaDDrain", "12288"
        ),
        lpu_stat("system.lpu.tmemLocal.dDrainBytes", "12288"),
    ),
    config=CONFIG_PATH,
    config_args=[
        "--binary",
        XTM_PROGRAM_PATH,
        "--binary-args",
        "pr18-flash-attn",
        "--max-tick",
        "1000000000",
    ],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
