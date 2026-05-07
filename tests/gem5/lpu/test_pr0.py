import re

from testlib import *


CONFIG_PATH = joinpath(config.base_dir, "configs", "lpu", "o3_lpu_system.py")


class MatchLpuTraceStats(verifier.MatchFileRegex):
    pass


gem5_verify_config(
    name="lpu_pr0_o3_smoke",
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
    name="lpu_pr0_o3_run_smoke",
    verifiers=(
        verifier.MatchRegex(
            re.compile(
                r"Exiting @ tick [0-9]+ because "
                r"exiting with last active thread context"
            ),
            match_stderr=False,
            match_stdout=True,
        ),
        verifier.MatchFileRegex(
            re.compile(r"system\.lpu\.o3\.xtmIssued"),
            filenames=(constants.gem5_simulation_stats,),
        ),
        MatchLpuTraceStats(
            re.compile(r"system\.lpu\.trace\.recordsEmitted"),
            filenames=(constants.gem5_simulation_stats,),
        ),
    ),
    fixtures=(),
    config=CONFIG_PATH,
    config_args=["--max-tick", "500000000"],
    valid_isas=(constants.riscv_tag,),
    valid_variants=(constants.opt_tag,),
    valid_hosts=constants.supported_hosts,
    length=constants.quick_tag,
)
