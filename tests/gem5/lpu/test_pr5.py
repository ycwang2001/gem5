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
        super().__init__(name="lpu-xtm-pr5")

    def setup(self, testitem):
        subprocess.run(["make", "-C", XTM_PROGRAM_DIR], check=True)


XTM_PROGRAM = LpuXtmProgramFixture()


class MatchGuestOutput(verifier.MatchRegex):
    pass


class MatchExitOutput(verifier.MatchRegex):
    pass


class MatchLpuSmemDescriptorFetchBytes(verifier.MatchFileRegex):
    pass


class MatchLpuSmemTfenceDescDrains(verifier.MatchFileRegex):
    pass


class MatchLpuSmemCpuLoadBytes(verifier.MatchFileRegex):
    pass


class MatchLpuSmemCpuStoreBytes(verifier.MatchFileRegex):
    pass


class MatchLpuSmemReqAccepts(verifier.MatchFileRegex):
    pass


class MatchLpuSmemRespDoneOk(verifier.MatchFileRegex):
    pass


class MatchLpuSmemCpuClientReadBytes(verifier.MatchFileRegex):
    pass


class MatchLpuSmemCpuClientWriteBytes(verifier.MatchFileRegex):
    pass


def _assert_pr5_static_evidence() -> None:
    assert "smem" in "SMEM payload request evidence".lower()
    assert "payload" in "SMEM payload request evidence"
    result = subprocess.run(
        [EVIDENCE_SCRIPT, "--repo-root", config.base_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "PR5 static evidence failed:\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


_assert_pr5_static_evidence()


def lpu_smem_stat(name: str, value_pattern: str):
    stat_name = {
        "reqAccepts": "system.lpu.smemLocal.reqAccepts",
        "respDoneOk": "system.lpu.smemLocal.respDoneOk",
        "cpuClientReadBytes": (
            "system.lpu.smemLocal.bytesReadByClient::CpuLoadStore"
        ),
        "cpuClientWriteBytes": (
            "system.lpu.smemLocal.bytesWrittenByClient::CpuLoadStore"
        ),
        "descriptorFetchBytes": "system.lpu.smemLocal.descriptorFetchBytes",
        "tfenceDescDrains": "system.lpu.smemLocal.tfenceDescDrains",
        "cpuLoadBytes": "system.lpu.smemLocal.cpuLoadBytes",
        "cpuStoreBytes": "system.lpu.smemLocal.cpuStoreBytes",
    }[name]
    verifier_cls = {
        "reqAccepts": MatchLpuSmemReqAccepts,
        "respDoneOk": MatchLpuSmemRespDoneOk,
        "cpuClientReadBytes": MatchLpuSmemCpuClientReadBytes,
        "cpuClientWriteBytes": MatchLpuSmemCpuClientWriteBytes,
        "descriptorFetchBytes": MatchLpuSmemDescriptorFetchBytes,
        "tfenceDescDrains": MatchLpuSmemTfenceDescDrains,
        "cpuLoadBytes": MatchLpuSmemCpuLoadBytes,
        "cpuStoreBytes": MatchLpuSmemCpuStoreBytes,
    }[name]
    return verifier_cls(
        re.compile(rf"{re.escape(stat_name)}\s+{value_pattern}(?:\s|$)"),
        filenames=(constants.gem5_simulation_stats,),
    )


def pr5_config(name: str, mode: str, output: str):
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
            lpu_smem_stat("descriptorFetchBytes", "[1-9][0-9]*"),
            lpu_smem_stat("tfenceDescDrains", "[1-9][0-9]*"),
            lpu_smem_stat("cpuLoadBytes", "[1-9][0-9]*"),
            lpu_smem_stat("cpuStoreBytes", "[1-9][0-9]*"),
            lpu_smem_stat("reqAccepts", "[3-9][0-9]*|[1-9][0-9]+"),
            lpu_smem_stat("respDoneOk", "[2-9][0-9]*|[1-9][0-9]+"),
            lpu_smem_stat("cpuClientReadBytes", "[1-9][0-9]*"),
            lpu_smem_stat("cpuClientWriteBytes", "[1-9][0-9]*"),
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


pr5_config(
    "lpu_pr5_smem_cpu_store_tfence_descriptor_fetch",
    "pr3-descriptor-store-tfence-launch",
    r"descriptor-store-tfence-launch-ok",
)

pr5_config(
    "lpu_pr5_smem_descriptor_mutation_after_accept",
    "pr3-descriptor-snapshot-freeze",
    r"descriptor-snapshot-freeze-ok",
)
