#!/usr/bin/env python3

import argparse
from pathlib import Path
import re
import sys
from typing import Optional


REQUIRED_DEBUG_FLAGS = (
    "LpuO3",
    "LpuTFE",
    "LpuToken",
    "LpuTAddr",
    "LpuScoreboard",
    "LpuSMEM",
    "LpuTMEM",
    "LpuDMA",
    "LpuTCP",
    "LpuLDST",
    "LpuMMA",
    "LpuSched",
    "LpuDrain",
    "LpuTrace",
)

REQUIRED_PARAM_CHECKS = (
    (
        "smem_base_alignment",
        "missing smem_base alignment validation in LPUTile::validateParams",
        re.compile(
            r"(smemBase\s*&)|(smemBase\s*%)|"
            r"(align[a-z_ ]{0,40}smemBase)|(smemBase[a-z_ ]{0,40}align)",
            re.IGNORECASE,
        ),
    ),
    (
        "smem_base_non_overlap",
        "missing smem_base non-overlap validation in LPUTile::validateParams",
        re.compile(
            r"(RangeSize\s*\(\s*smemBase\s*,\s*smemSize\s*\).{0,160}"
            r"(intersects|contains|isSubset|mergesWith|overlap))|"
            r"((intersects|contains|isSubset|mergesWith|overlap).{0,160}"
            r"RangeSize\s*\(\s*smemBase\s*,\s*smemSize\s*\))|"
            r"((mem[_ ]?ranges?|physical map).{0,160}smemBase)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "completion_entries",
        "missing exact completion_entries == 64 validation",
        re.compile(r"\bcompletionEntries\s*!=\s*64\b"),
    ),
    (
        "smem_profile",
        "missing v1.2 smem_profile validation",
        re.compile(r'\bsmemProfile\s*!=\s*"smem_lpu_256k_2bg"'),
    ),
    (
        "tmem_profile",
        "missing v1.2 tmem_profile validation",
        re.compile(r'\btmemProfile\s*!=\s*"tmem_lpu_256k_4bg_512B"'),
    ),
    (
        "functional_backend",
        "missing configured functional_backend validation",
        re.compile(r'\bfunctionalBackend\s*!=\s*"internal"'),
    ),
)

PLAN_PR0_FILE_MARKERS = (
    "src/lpu/SConscript",
    "LPUTile.py",
    "LPUTile.hh/.cc",
    "Debug flags",
    "Drain/serialize skeleton",
    "Basic config script",
    "No functional claims yet",
)

ALLOWED_PR0_FILES = {
    "SConscript",
    "LPUTile.py",
    "LPUTile.hh",
    "LPUTile.cc",
}

FUNCTIONAL_MODULE_MARKERS = {
    "CompletionTable": ("token", "state"),
    "TensorFrontEnd": ("descriptor", "token"),
    "TAddrTable": ("state",),
    "SmemSubsystem": ("smem", "payload"),
    "TmemSubsystem": ("tmem", "payload"),
    "TensorScheduler": ("state",),
    "RangeScoreboard": ("state",),
    "RegGroupScoreboard": ("state",),
    "DmaEngine": ("payload",),
    "TcpEngine": ("tcp", "payload"),
    "LdstEngine": ("ldst", "payload"),
    "MmaEngine": ("mma", "payload"),
    "TensorFunctionalBackend": ("payload",),
}

TOPIC_TOKENS = (
    "payload",
    "functional",
    "state",
    "token",
    "descriptor",
    "gemm",
    "flash",
    "tmma",
    "tdma",
    "tcp",
    "ldst",
    "mma",
    "smem",
    "tmem",
)

TOPIC_TOKEN_RE = re.compile(
    r"\b(" + "|".join(re.escape(token) for token in TOPIC_TOKENS) + r")\b",
    re.IGNORECASE,
)

CLAIM_RE = re.compile(
    r"("
    r"\b(implement|implements|implemented|support|supports|supported|"
    r"execute|executes|executed|handle|handles|handled|complete|completes|"
    r"completed|validate|validates|validated)\b.{0,80}\b("
    r"payload|functional|gemm|flash|tmma|tdma|tcp|ldst|mma|"
    r"token lifecycle|descriptor|state machine|tensor op"
    r")\b"
    r"|"
    r"\b(payload|functional|gemm|flash|tmma|tdma|tcp|ldst|mma|"
    r"token lifecycle|descriptor|state machine|tensor op)\b"
    r".{0,40}\b(is|are|was|were|be|been)\b.{0,20}\b("
    r"implemented|supported|executed|handled|completed|validated"
    r")\b"
    r")",
    re.IGNORECASE,
)

NEGATED_CLAIM_RE = re.compile(
    r"("
    r"\b(do(?:es)?\s+not|did\s+not|without|unimplemented|stub)\b"
    r".{0,40}\b(implement|implemented|support|supported|execute|executed|"
    r"handle|handled|complete|completed|validate|validated)\b"
    r"|"
    r"\b(not implemented|not supported|not executed|not handled|"
    r"not completed|not validated)\b"
    r")",
    re.IGNORECASE,
)

TEST_ASSERT_RE = re.compile(
    r"\bassert\s*\(|\bassert\b|\b(?:EXPECT|ASSERT)_[A-Z0-9_]+\s*\(|"
    r"\bpytest\b|\bunittest\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate PR0 static evidence for the LPUTile shell."
    )
    parser.add_argument(
        "--repo-root",
        default=Path(__file__).resolve().parents[3],
        type=Path,
        help="Path to the gem5-lpu repository root.",
    )
    return parser.parse_args()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def relative_to(root: Path, path: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def add_failure(
    failures,
    code: str,
    path: str,
    detail: str,
    line: int = 0,
) -> None:
    failures.append((code, path, line, detail))


def require_file(
    repo_root: Path, failures, rel_path: str
) -> Optional[Path]:
    path = repo_root / rel_path
    if not path.is_file():
        add_failure(failures, "missing-file", rel_path, "required file missing")
        return None
    return path


def iter_lpu_source_files(repo_root: Path):
    src_root = repo_root / "src" / "lpu"
    if not src_root.exists():
        return
    for path in sorted(src_root.rglob("*")):
        if path.is_file() and (
            path.name == "SConscript" or path.suffix in {".py", ".hh", ".cc"}
        ):
            yield path


def iter_test_files(repo_root: Path):
    for rel in ("tests/gem5/lpu", "tests/pyunit/lpu"):
        test_root = repo_root / rel
        if not test_root.exists():
            continue
        for path in sorted(test_root.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".cc", ".hh"}:
                if path.name == "check_pr_evidence.py":
                    continue
                yield path


def iter_meaningful_lines(path: Path):
    for lineno, raw_line in enumerate(read_text(path).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        yield lineno, raw_line


def collect_test_evidence(repo_root: Path):
    evidence = []
    for path in iter_test_files(repo_root):
        rel_path = relative_to(repo_root, path)
        for lineno, line in iter_meaningful_lines(path):
            if not TEST_ASSERT_RE.search(line):
                continue
            topics = {
                match.group(1).lower()
                for match in TOPIC_TOKEN_RE.finditer(line)
            }
            if topics:
                evidence.append((rel_path, lineno, topics))
    return evidence


def has_matching_evidence(test_evidence, required_topics) -> bool:
    if not required_topics:
        return bool(test_evidence)

    for _path, _lineno, topics in test_evidence:
        if required_topics.intersection(topics):
            return True

    return False


def validate_plan_convention(repo_root: Path, failures) -> None:
    plan_path = repo_root / "progress" / "plan_b_spec_driven_coding_implementation.md"
    if plan_path.is_file():
        plan_text = read_text(plan_path)
        for marker in PLAN_PR0_FILE_MARKERS:
            if marker not in plan_text:
                add_failure(
                    failures,
                    "plan-convention",
                    relative_to(repo_root, plan_path),
                    f"missing PR0 plan marker: {marker}",
                )


def validate_sconscript(repo_root: Path, failures, path: Path) -> None:
    text = read_text(path)
    rel_path = relative_to(repo_root, path)

    if not re.search(r'SimObject\(\s*["\']LPUTile\.py["\']', text):
        add_failure(
            failures,
            "simobject-registration",
            rel_path,
            'missing SimObject("LPUTile.py") registration',
        )

    if not re.search(r'Source\(\s*["\']LPUTile\.cc["\']', text):
        add_failure(
            failures,
            "source-registration",
            rel_path,
            'missing Source("LPUTile.cc") registration',
        )

    declared_flags = set(
        re.findall(r'DebugFlag\(\s*["\']([A-Za-z0-9_]+)["\']', text)
    )
    for flag in REQUIRED_DEBUG_FLAGS:
        if flag not in declared_flags:
            add_failure(
                failures,
                "debug-flag",
                rel_path,
                f"missing {flag}",
            )


def validate_python_simobject(repo_root: Path, failures, path: Path) -> None:
    text = read_text(path)
    rel_path = relative_to(repo_root, path)

    checks = (
        (
            re.compile(
                r"^\s*class\s+LPUTile\s*\(\s*ClockedObject\s*\)\s*:",
                re.MULTILINE,
            ),
            "missing class LPUTile(ClockedObject)",
            "simobject-python",
        ),
        (
            re.compile(r'^\s*type\s*=\s*["\']LPUTile["\']', re.MULTILINE),
            'missing type = "LPUTile"',
            "simobject-python",
        ),
        (
            re.compile(
                r'^\s*cxx_class\s*=\s*["\'][^"\']*LPUTile["\']',
                re.MULTILINE,
            ),
            "missing cxx_class for LPUTile",
            "simobject-python",
        ),
        (
            re.compile(
                r'^\s*cxx_header\s*=\s*["\'][^"\']*LPUTile\.hh["\']',
                re.MULTILINE,
            ),
            "missing plan-level cxx_header ending in LPUTile.hh",
            "simobject-python",
        ),
        (
            re.compile(r"^\s*cpu_side\s*=\s*ResponsePort\s*\(", re.MULTILINE),
            "missing cpu_side ResponsePort declaration",
            "port",
        ),
        (
            re.compile(r"^\s*gmem\s*=\s*RequestPort\s*\(", re.MULTILINE),
            "missing gmem RequestPort declaration",
            "port",
        ),
    )

    for pattern, detail, code in checks:
        if not pattern.search(text):
            add_failure(failures, code, rel_path, detail)


def validate_header(repo_root: Path, failures, path: Path) -> None:
    text = read_text(path)
    rel_path = relative_to(repo_root, path)

    checks = (
        (
            re.compile(r"\bclass\s+LPUTile\s*:\s*public\s+ClockedObject\b"),
            "missing class LPUTile : public ClockedObject",
            "simobject-header",
        ),
        (
            re.compile(r"\bPARAMS\s*\(\s*LPUTile\s*\)"),
            "missing PARAMS(LPUTile)",
            "simobject-header",
        ),
        (
            re.compile(r"\bgetPort\s*\("),
            "missing getPort declaration",
            "port",
        ),
        (
            re.compile(r"\bdrain\s*\(\s*\)"),
            "missing drain hook declaration",
            "lifecycle",
        ),
        (
            re.compile(r"\bdrainResume\s*\(\s*\)"),
            "missing drainResume hook declaration",
            "lifecycle",
        ),
        (
            re.compile(r"\bserialize\s*\(\s*CheckpointOut\s*&"),
            "missing serialize hook declaration",
            "lifecycle",
        ),
        (
            re.compile(r"\bunserialize\s*\(\s*CheckpointIn\s*&"),
            "missing unserialize hook declaration",
            "lifecycle",
        ),
        (
            re.compile(r"\bstruct\s+LpuStatsRoot\b(?!\s*:\s*public)"),
            "LpuStatsRoot must not be merged as an unnamed statistics::Group",
            "stats",
        ),
    )

    for pattern, detail, code in checks:
        if not pattern.search(text):
            add_failure(failures, code, rel_path, detail)

    if "cpuSidePort" not in text and "cpu_side" not in text:
        add_failure(
            failures,
            "port",
            rel_path,
            "missing cpu_side or cpuSidePort member naming",
        )

    if "gmemPort" not in text and "gmem" not in text:
        add_failure(
            failures,
            "port",
            rel_path,
            "missing gmem or gmemPort member naming",
        )


def validate_source(repo_root: Path, failures, path: Path) -> None:
    text = read_text(path)
    rel_path = relative_to(repo_root, path)

    checks = (
        (
            re.compile(r"\bLPUTile::LPUTile\s*\("),
            "missing LPUTile constructor definition",
            "simobject-source",
        ),
        (
            re.compile(r"\bLPUTile::getPort\s*\("),
            "missing getPort definition",
            "port",
        ),
        (
            re.compile(r'"cpu_side"'),
            'missing "cpu_side" dispatch in getPort',
            "port",
        ),
        (
            re.compile(r'"gmem"'),
            'missing "gmem" dispatch in getPort',
            "port",
        ),
        (
            re.compile(r"\bLPUTile::drain\s*\("),
            "missing drain hook definition",
            "lifecycle",
        ),
        (
            re.compile(r"\bLPUTile::drainResume\s*\("),
            "missing drainResume hook definition",
            "lifecycle",
        ),
        (
            re.compile(r"\bLPUTile::serialize\s*\("),
            "missing serialize hook definition",
            "lifecycle",
        ),
        (
            re.compile(r"\bLPUTile::unserialize\s*\("),
            "missing unserialize hook definition",
            "lifecycle",
        ),
        (
            re.compile(r"\bClockedObject::serialize\s*\(\s*cp\s*\)"),
            "missing ClockedObject::serialize(cp) in LPUTile::serialize",
            "lifecycle",
        ),
        (
            re.compile(r"\bClockedObject::unserialize\s*\(\s*cp\s*\)"),
            "missing ClockedObject::unserialize(cp) in LPUTile::unserialize",
            "lifecycle",
        ),
        (
            re.compile(
                r"LpuStatsRoot::LpuStatsRoot\s*\([^)]*parent[^)]*\)"
                r"\s*:\s*o3\s*\(\s*parent\s*\).*"
                r"smem\s*\(\s*parent\s*,\s*\"smem\"\s*\).*"
                r"tmem\s*\(\s*parent\s*,\s*\"tmem\"\s*\)",
                re.DOTALL,
            ),
            "LPU stats groups must be registered directly under LPUTile",
            "stats",
        ),
    )

    for pattern, detail, code in checks:
        if not pattern.search(text):
            add_failure(failures, code, rel_path, detail)

    validate_params_match = re.search(
        r"LPUTile::validateParams\s*\([^)]*\)\s*const\s*\{(?P<body>.*?)^\}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if not validate_params_match:
        add_failure(
            failures,
            "config-validation",
            rel_path,
            "missing LPUTile::validateParams definition",
        )
        return

    validate_params_body = validate_params_match.group("body")
    for _name, detail, pattern in REQUIRED_PARAM_CHECKS:
        if not pattern.search(validate_params_body):
            add_failure(
                failures,
                "config-validation",
                rel_path,
                detail,
            )


def validate_no_non_pr0_claims(repo_root: Path, failures) -> None:
    test_evidence = collect_test_evidence(repo_root)

    for path in iter_lpu_source_files(repo_root):
        rel_path = relative_to(repo_root, path)
        if rel_path == "src/lpu/SConscript":
            continue

        text = read_text(path)

        if path.name not in ALLOWED_PR0_FILES:
            required_topics = set()
            for marker, topics in FUNCTIONAL_MODULE_MARKERS.items():
                if marker in text:
                    required_topics.update(topics)
            if required_topics and not has_matching_evidence(
                test_evidence, required_topics
            ):
                add_failure(
                    failures,
                    "non-pr0-claim",
                    rel_path,
                    "non-PR0 module marker present without payload/state tests",
                )

        for lineno, line in iter_meaningful_lines(path):
            if not CLAIM_RE.search(line):
                continue
            if NEGATED_CLAIM_RE.search(line):
                continue

            required_topics = {
                match.group(1).lower()
                for match in TOPIC_TOKEN_RE.finditer(line)
            }
            if not has_matching_evidence(test_evidence, required_topics):
                add_failure(
                    failures,
                    "non-pr0-claim",
                    rel_path,
                    "functional claim marker without payload/state tests",
                    line=lineno,
                )


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()

    failures = []

    try:
        validate_plan_convention(repo_root, failures)

        sconscript = require_file(repo_root, failures, "src/lpu/SConscript")
        py_path = require_file(repo_root, failures, "src/lpu/LPUTile.py")
        hh_path = require_file(repo_root, failures, "src/lpu/LPUTile.hh")
        cc_path = require_file(repo_root, failures, "src/lpu/LPUTile.cc")

        if sconscript:
            validate_sconscript(repo_root, failures, sconscript)
        if py_path:
            validate_python_simobject(repo_root, failures, py_path)
        if hh_path:
            validate_header(repo_root, failures, hh_path)
        if cc_path:
            validate_source(repo_root, failures, cc_path)

        validate_no_non_pr0_claims(repo_root, failures)
    except OSError as exc:
        print(f"PR0 evidence: ERROR\nERROR {exc}")
        return 2

    if failures:
        print("PR0 evidence: FAIL")
        for code, path, line, detail in sorted(failures):
            location = path
            if line:
                location = f"{location}:{line}"
            print(f"FAIL {code} {location} {detail}")
        return 1

    print("PR0 evidence: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
