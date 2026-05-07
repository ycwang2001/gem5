import re
import subprocess

from testlib import *


CONFIG_PATH = joinpath(config.base_dir, "configs", "lpu", "o3_lpu_system.py")
EVIDENCE_SCRIPT = joinpath(
    config.base_dir, "tests", "gem5", "lpu", "check_pr_evidence.py"
)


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
