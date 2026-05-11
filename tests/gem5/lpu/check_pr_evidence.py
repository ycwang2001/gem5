#!/usr/bin/env python3

import argparse
import json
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

ALLOWED_LPU_SOURCE_FILES = {
    "SConscript",
    "LPUTile.py",
    "LPUTile.hh",
    "LPUTile.cc",
    "Xtm.hh",
    "LpuO3Bridge.hh",
    "LpuO3Bridge.cc",
}

XTM_MNEMONICS = (
    "tdma",
    "tcp",
    "tmma.launch",
    "tld",
    "tst",
    "talloc",
    "tfree",
    "tquery",
    "twait",
    "tfence.desc",
)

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
    r"\b(do(?:es)?\s+not|did\s+not|can(?:not|'t)|without|"
    r"unimplemented|stub)\b"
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


def function_call_block(text: str, func_name: str, name: str) -> Optional[str]:
    marker = f'name="{name}"'
    marker_index = text.find(marker)
    if marker_index == -1:
        return None

    call_start = text.rfind(f"{func_name}(", 0, marker_index)
    if call_start == -1:
        return None

    depth = 0
    for index in range(call_start, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[call_start:index + 1]

    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate static evidence for the LPUTile PR0-PR2 shell."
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
            re.compile(r"\bLpuStatsRoot\s+stats\s*;"),
            "missing LpuStatsRoot stats member",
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
            re.compile(r"\bstats\s*\(\s*this\s*\)"),
            "missing LpuStatsRoot construction under LPUTile",
            "stats",
        ),
    )

    for pattern, detail, code in checks:
        if not pattern.search(text):
            add_failure(failures, code, rel_path, detail)

    stats_source = repo_root / "src" / "lpu" / "common" / "lpu_stats.cc"
    if stats_source.is_file():
        stats_text = read_text(stats_source)
        if not re.search(
            r"LpuStatsRoot::LpuStatsRoot\s*\([^)]*parent[^)]*\)"
            r"\s*:\s*o3\s*\(\s*parent\s*\).*"
            r"mma\s*\(\s*parent\s*\).*"
            r"drain\s*\(\s*parent\s*\).*"
            r"checkpoint\s*\(\s*parent\s*\).*"
            r"trace\s*\(\s*parent\s*\)",
            stats_text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "stats",
                relative_to(repo_root, stats_source),
                "LPU root stats groups must be registered under LPUTile",
            )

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

        if path.name not in ALLOWED_LPU_SOURCE_FILES:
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


def require_text(
    failures,
    path: Path,
    pattern: str,
    detail: str,
    code: str = "pr1-evidence",
    flags: int = 0,
) -> None:
    text = read_text(path)
    if not re.search(pattern, text, flags):
        add_failure(failures, code, relative_to(path.parents[3], path), detail)


def validate_xtm_docs(repo_root: Path, failures) -> None:
    doc_root = repo_root.parent / "docs"
    bridge_spec = doc_root / "impl" / "specs" / "01_o3_xtm_bridge_spec.md"
    isa_spec = doc_root / "isa" / "xtm" / "xtm_matrix_extension_spec_v1_2.md"
    summary = doc_root / "impl" / "lpu_module_spec_authoring_summary.md"

    if not bridge_spec.is_file():
        return

    bridge_text = read_text(bridge_spec)
    rel_bridge = relative_to(repo_root.parent, bridge_spec)
    if "custom-0" not in bridge_text or "opcode[6:0] = 0b0001011" not in bridge_text:
        add_failure(
            failures,
            "xtm-encoding-spec",
            rel_bridge,
            "missing authoritative custom-0 XTM encoding allocation",
        )
    for mnemonic in XTM_MNEMONICS:
        if f"`{mnemonic}" not in bridge_text:
            add_failure(
                failures,
                "xtm-encoding-spec",
                rel_bridge,
                f"missing XTM encoding row for {mnemonic}",
            )

    if isa_spec.is_file() and "01_o3_xtm_bridge_spec.md" not in read_text(isa_spec):
        add_failure(
            failures,
            "xtm-encoding-spec",
            relative_to(repo_root.parent, isa_spec),
            "ISA spec does not cross-reference the authoritative encoding table",
        )

    if summary.is_file() and "XTM encoding authority repair" not in read_text(summary):
        add_failure(
            failures,
            "xtm-encoding-spec",
            relative_to(repo_root.parent, summary),
            "delivery summary does not record the encoding authority repair",
        )


def _load_json_evidence(repo_root: Path, failures, rel_path: str):
    path = require_file(repo_root, failures, rel_path)
    if not path:
        return None
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        add_failure(
            failures,
            "json-parse",
            rel_path,
            f"invalid JSON: {exc}",
            line=exc.lineno,
        )
        return None


def _rvv_source_mnemonics(repo_root: Path, failures, rel_sources) -> set[str]:
    macro_to_mnemonic = {
        "VSETVLI_M2": "vsetvli",
        "VSETVLI_M1": "vsetvli",
        "VLE32": "vle32.v",
        "VSE32": "vse32.v",
        "VFADD": "vfadd.vv",
        "VFSUB": "vfsub.vv",
        "VFMUL": "vfmul.vv",
        "VFMAX": "vfmax.vv",
        "VFREDMAX": "vfredmax.vs",
        "VFREDUSUM": "vfredusum.vs",
        "XVEXP": "xtm_xvexp",
        "XVRCP": "xtm_xvrcp",
    }
    direct_pattern = re.compile(
        r"\b(vsetvli|vsetvl|vsetivli|vle\d+\.v|vse\d+\.v|"
        r"vf[a-z0-9]+\.v[sv]|vfred[a-z0-9]+\.vs)\b"
    )
    macro_pattern = re.compile(r"\b([A-Z][A-Z0-9_]*)\s*\(")

    found = set()
    for rel_path in rel_sources:
        path = repo_root.parent / rel_path
        if not path.is_file():
            add_failure(
                failures,
                "missing-file",
                rel_path,
                "required RVV audit source missing",
            )
            continue
        text = read_text(path)
        found.update(match.group(1) for match in direct_pattern.finditer(text))
        for match in macro_pattern.finditer(text):
            mnemonic = macro_to_mnemonic.get(match.group(1))
            if mnemonic is not None:
                found.add(mnemonic)
    return found


def validate_pr14_rvv_audit(repo_root: Path, failures) -> None:
    manifest_rel = "tests/gem5/lpu/manifests/rvv_opcode_audit.json"
    manifest = _load_json_evidence(repo_root, failures, manifest_rel)
    if manifest is None:
        return

    rel_sources = manifest.get("sourceFiles", [])
    if not isinstance(rel_sources, list) or not rel_sources:
        add_failure(
            failures,
            "pr14-evidence",
            manifest_rel,
            "missing non-empty sourceFiles list",
        )
        rel_sources = []
    for rel_path in rel_sources:
        require_file(repo_root.parent, failures, rel_path)

    rows = manifest.get("rows", [])
    if not isinstance(rows, list) or not rows:
        add_failure(
            failures,
            "pr14-evidence",
            manifest_rel,
            "missing non-empty rows list",
        )
        return

    row_by_mnemonic = {}
    required_by_class = {
        "Config": False,
        "FP": False,
        "LoadStore": False,
        "Reduction": False,
        "CustomSfu": False,
    }
    allowed_classes = set(required_by_class)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"row {index} is not an object",
            )
            continue
        mnemonic = row.get("mnemonic")
        if not isinstance(mnemonic, str) or not mnemonic:
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"row {index} missing mnemonic",
            )
            continue
        if mnemonic in row_by_mnemonic:
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"duplicate mnemonic {mnemonic}",
            )
        row_by_mnemonic[mnemonic] = row

        fu_class = row.get("fuClass")
        if fu_class not in allowed_classes:
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} has invalid fuClass {fu_class!r}",
            )
        elif bool(row.get("requiredForGemm")) or bool(
            row.get("requiredForFlashAttention")
        ):
            required_by_class[fu_class] = True

        for field in (
            "encodingMask",
            "decodeImplemented",
            "executeImplemented",
            "maskTailImplemented",
            "memoryImplemented",
            "complianceTest",
        ):
            if field not in row:
                add_failure(
                    failures,
                    "pr14-evidence",
                    manifest_rel,
                    f"{mnemonic} missing field {field}",
                )

        if row.get("encodingMask") in ("", None):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing encodingMask",
            )
        if not row.get("decodeImplemented"):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing decode implementation",
            )
        if not row.get("executeImplemented"):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing execute implementation",
            )
        if fu_class == "LoadStore" and not row.get("memoryImplemented"):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing memory implementation",
            )
        if fu_class != "Config" and not row.get("maskTailImplemented"):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing mask/tail implementation",
            )
        if not row.get("complianceTest"):
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"{mnemonic} missing compliance test name",
            )

    for fu_class, present in required_by_class.items():
        if not present:
            add_failure(
                failures,
                "pr14-evidence",
                manifest_rel,
                f"missing required audited FU class {fu_class}",
            )

    source_mnemonics = _rvv_source_mnemonics(
        repo_root, failures, rel_sources)
    for mnemonic in sorted(source_mnemonics - set(row_by_mnemonic)):
        add_failure(
            failures,
            "pr14-evidence",
            manifest_rel,
            f"source RVV mnemonic {mnemonic} missing from audit manifest",
        )

    decoder = repo_root / "src" / "arch" / "riscv" / "isa" / "decoder.isa"
    if decoder.is_file():
        decoder_text = read_text(decoder)
        for marker in (
            "XtmVectorSfu::xtm_xvexp",
            "XtmVectorSfu::xtm_xvrcp",
            "SimdFloatMiscOp",
            "SimdFloatDivOp",
        ):
            if marker not in decoder_text:
                add_failure(
                    failures,
                    "pr14-evidence",
                    "src/arch/riscv/isa/decoder.isa",
                    f"missing custom vector SFU decoder marker {marker}",
                )

    xtm_formats = (
        repo_root / "src" / "arch" / "riscv" / "isa" / "formats" / "xtm.isa"
    )
    if xtm_formats.is_file():
        text = read_text(xtm_formats)
        for marker in (
            "def format XtmVectorSfu",
            "XtmVectorSfuInst",
            "xtm vector SFU requires SEW=32",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr14-evidence",
                    "src/arch/riscv/isa/formats/xtm.isa",
                    f"missing custom vector SFU format marker {marker}",
                )

    xtm_hh = repo_root / "src" / "arch" / "riscv" / "insts" / "xtm.hh"
    if xtm_hh.is_file() and "class XtmVectorSfuInst" not in read_text(xtm_hh):
        add_failure(
            failures,
            "pr14-evidence",
            "src/arch/riscv/insts/xtm.hh",
            "missing XtmVectorSfuInst declaration",
        )
    xtm_cc = repo_root / "src" / "arch" / "riscv" / "insts" / "xtm.cc"
    if xtm_cc.is_file():
        text = read_text(xtm_cc)
        for marker in (
            "XtmVectorSfuInst::execute",
            "updateVPUStatus",
            "vtype_regs_per_group",
            "vecRegClass[machInst.vs1 + reg]",
            "elem_mask",
            "xc->setRegOperand",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr14-evidence",
                    "src/arch/riscv/insts/xtm.cc",
                    f"missing custom vector SFU execute marker {marker}",
                )


def validate_pr1_xtm_bridge(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/Xtm.hh",
        "src/lpu/o3/LpuO3Bridge.hh",
        "src/lpu/o3/LpuO3Bridge.cc",
        "src/arch/riscv/insts/xtm.hh",
        "src/arch/riscv/insts/xtm.cc",
        "src/arch/riscv/isa/formats/xtm.isa",
        "src/cpu/o3/BaseO3CPU.py",
        "src/cpu/o3/cpu.hh",
        "src/cpu/o3/cpu.cc",
        "src/cpu/o3/commit.cc",
        "src/cpu/o3/iew.hh",
        "src/cpu/o3/iew.cc",
        "src/cpu/o3/inst_queue.hh",
        "src/cpu/o3/inst_queue.cc",
    )
    paths = {rel: require_file(repo_root, failures, rel) for rel in required}

    decoder = repo_root / "src" / "arch" / "riscv" / "isa" / "decoder.isa"
    formats = repo_root / "src" / "arch" / "riscv" / "isa" / "formats" / "formats.isa"
    includes = repo_root / "src" / "arch" / "riscv" / "isa" / "includes.isa"
    sconscript = repo_root / "src" / "arch" / "riscv" / "insts" / "SConscript"
    config_path = repo_root / "configs" / "lpu" / "o3_lpu_system.py"
    lpu_sconscript = repo_root / "src" / "lpu" / "SConscript"
    smoke_input = repo_root / "tests" / "gem5" / "lpu" / "input" / "xtm_custom0_smoke.S"
    pr1_test = repo_root / "tests" / "gem5" / "lpu" / "test_pr1.py"
    pr1_prog_make = repo_root / "tests" / "test-progs" / "lpu-xtm-pr1" / "Makefile"
    pr1_prog_src = repo_root / "tests" / "test-progs" / "lpu-xtm-pr1" / "src" / "lpu-xtm-pr1.c"

    for path in (decoder, formats, includes, sconscript, config_path,
                 lpu_sconscript, smoke_input, pr1_test,
                 pr1_prog_make, pr1_prog_src):
        if not path.is_file():
            add_failure(
                failures,
                "missing-file",
                relative_to(repo_root, path),
                "required PR1 integration file missing",
            )

    if paths["src/lpu/Xtm.hh"]:
        text = read_text(paths["src/lpu/Xtm.hh"])
        for marker in ("XtmO3Result", "Completed", "RetryLater", "SyncFault"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/Xtm.hh",
                    f"missing {marker} in XTM O3 response contract",
                )

    if paths["src/arch/riscv/insts/xtm.cc"]:
        text = read_text(paths["src/arch/riscv/insts/xtm.cc"])
        for marker in ("IsNonSpeculative", "IsUnverifiable", "IllegalInstFault"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/arch/riscv/insts/xtm.cc",
                    f"missing XTM StaticInst marker {marker}",
                )
        if "reservedFieldsValid" not in text:
            add_failure(
                failures,
                "pr1-evidence",
                "src/arch/riscv/insts/xtm.cc",
                "missing reserved-register encoding validation",
            )

    if decoder.is_file():
        text = read_text(decoder)
        if not re.search(r"0x02:\s+decode\s+FUNCT3", text):
            add_failure(
                failures,
                "pr1-evidence",
                "src/arch/riscv/isa/decoder.isa",
                "missing custom-0 OPCODE5 decode block",
            )
        for mnemonic in XTM_MNEMONICS:
            if mnemonic.replace(".", "_") not in text and f'mnemonic="{mnemonic}"' not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/arch/riscv/isa/decoder.isa",
                    f"missing decoder wiring for {mnemonic}",
                )

    if formats.is_file() and '##include "xtm.isa"' not in read_text(formats):
        add_failure(
            failures,
            "pr1-evidence",
            "src/arch/riscv/isa/formats/formats.isa",
            "missing xtm.isa include",
        )

    if includes.is_file() and "arch/riscv/insts/xtm.hh" not in read_text(includes):
        add_failure(
            failures,
            "pr1-evidence",
            "src/arch/riscv/isa/includes.isa",
            "missing generated decoder include for XtmInst",
        )

    if sconscript.is_file() and "xtm.cc" not in read_text(sconscript):
        add_failure(
            failures,
            "pr1-evidence",
            "src/arch/riscv/insts/SConscript",
            "missing xtm.cc source registration",
        )

    if lpu_sconscript.is_file() and "o3/LpuO3Bridge.cc" not in read_text(lpu_sconscript):
        add_failure(
            failures,
            "pr1-evidence",
            "src/lpu/SConscript",
            "missing LpuO3Bridge.cc source registration",
        )

    if paths["src/lpu/Xtm.hh"] and require_file(repo_root, failures, "src/lpu/LPUTile.hh"):
        lpu_hh = read_text(repo_root / "src" / "lpu" / "LPUTile.hh")
        for marker in ("tryExecuteAtRobHead", "std::unique_ptr<LpuO3Bridge>", "friend class LpuO3Bridge"):
            if marker not in lpu_hh:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/LPUTile.hh",
                    f"missing LPUTile bridge ownership marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in ("tryExecuteAtRobHead", "o3Bridge(std::make_unique<LpuO3Bridge>(*this))",
                       "return o3Bridge->tryExecuteAtRobHead(cmd);"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile bridge response marker {marker}",
                )

    bridge_hh = paths["src/lpu/o3/LpuO3Bridge.hh"]
    if bridge_hh:
        text = read_text(bridge_hh)
        for marker in ("class LpuO3Bridge", "XtmO3Response tryExecuteAtRobHead"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/o3/LpuO3Bridge.hh",
                    f"missing bridge interface marker {marker}",
                )

    bridge_cc = paths["src/lpu/o3/LpuO3Bridge.cc"]
    if bridge_cc:
        text = read_text(bridge_cc)
        for marker in ("owner.stats.recordO3CommitAttempt", "XtmOpcode::Twait",
                       "XtmO3Result::RetryLater",
                       "XtmO3Result::SyncFault"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/o3/LpuO3Bridge.cc",
                    f"missing bridge shell behavior marker {marker}",
                )

    base_o3 = paths["src/cpu/o3/BaseO3CPU.py"]
    if base_o3 and "Param.LPUTile" not in read_text(base_o3):
        add_failure(
            failures,
            "pr1-evidence",
            "src/cpu/o3/BaseO3CPU.py",
            "missing typed O3 CPU LPU parameter",
        )

    commit = paths["src/cpu/o3/commit.cc"]
    if commit:
        text = read_text(commit)
        for marker in (
            "dynamic_cast<const RiscvISA::XtmInst",
            "tryExecuteAtRobHead",
            "completeDirectNonSpec",
            "XtmO3Result::RetryLater",
            "XtmO3Result::Completed",
            "XtmO3Result::SyncFault",
            "setRegOperand",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/cpu/o3/commit.cc",
                    f"missing O3 XTM bridge marker {marker}",
                )
        xtm_block = re.search(
            r"dynamic_cast<const RiscvISA::XtmInst.*?\}\s*else\s*\{",
            text,
            re.DOTALL,
        )
        if not xtm_block or "nonSpecSeqNum" in xtm_block.group(0):
            add_failure(
                failures,
                "pr1-evidence",
                "src/cpu/o3/commit.cc",
                "XTM path must not route through generic IEW nonSpecSeqNum",
            )

    if paths["src/cpu/o3/iew.hh"] and "completeDirectNonSpec" not in read_text(paths["src/cpu/o3/iew.hh"]):
        add_failure(
            failures,
            "pr1-evidence",
            "src/cpu/o3/iew.hh",
            "missing direct non-spec completion helper declaration",
        )

    if paths["src/cpu/o3/iew.cc"]:
        text = read_text(paths["src/cpu/o3/iew.cc"])
        for marker in ("completeDirectNonSpec", "discardNonSpec", "inst->clearInIQ()",
                       "instQueue.wakeDependents(inst)", "scoreboard->setReg"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/cpu/o3/iew.cc",
                    f"missing direct non-spec completion marker {marker}",
                )

    if paths["src/cpu/o3/inst_queue.hh"] and "discardNonSpec" not in read_text(paths["src/cpu/o3/inst_queue.hh"]):
        add_failure(
            failures,
            "pr1-evidence",
            "src/cpu/o3/inst_queue.hh",
            "missing non-spec discard helper declaration",
        )

    if paths["src/cpu/o3/inst_queue.cc"]:
        text = read_text(paths["src/cpu/o3/inst_queue.cc"])
        for marker in ("InstructionQueue::discardNonSpec", "nonSpecInsts.find(inst)",
                       "nonSpecInsts.erase(inst_it)"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/cpu/o3/inst_queue.cc",
                    f"missing non-spec discard helper marker {marker}",
                )

    if config_path.is_file() and "system.cpu.lpu = system.lpu" not in read_text(config_path):
        add_failure(
            failures,
            "pr1-evidence",
            "configs/lpu/o3_lpu_system.py",
            "PR0/PR1 smoke config does not wire CPU to LPUTile",
        )
    if config_path.is_file() and "--binary-args" not in read_text(config_path):
        add_failure(
            failures,
            "pr1-evidence",
            "configs/lpu/o3_lpu_system.py",
            "PR1 smoke config does not pass through guest binary arguments",
        )

    if smoke_input.is_file():
        smoke_text = read_text(smoke_input)
        if smoke_text.count(".insn r 0x0b") < len(XTM_MNEMONICS):
            add_failure(
                failures,
                "pr1-evidence",
                "tests/gem5/lpu/input/xtm_custom0_smoke.S",
                "missing one or more custom-0 .insn smoke encodings",
            )

    if pr1_test.is_file():
        text = read_text(pr1_test)
        for marker in ("EVIDENCE_SCRIPT", "_assert_pr1_static_evidence",
                       "gem5_verify_config(", "lpu_pr1_o3_instantiate"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "tests/gem5/lpu/test_pr1.py",
                    f"missing PR1 static coverage marker {marker}",
                )
        runtime_scenarios = (
            (
                "wrong_path_tmma_launch_no_token",
                "wrongpath-tmma-launch",
                "wrongpath-tmma-launch-ok",
                {"xtmIssued": "0", "xtmAccepted": "0", "xtmRetries": "0",
                 "xtmSquashed": "0"},
            ),
            (
                "wrong_path_tdma_no_queue_entry",
                "wrongpath-tdma",
                "wrongpath-tdma-ok",
                {"xtmIssued": "0", "xtmAccepted": "0", "xtmRetries": "0",
                 "xtmSquashed": "0"},
            ),
            (
                "wrong_path_tfree_no_release",
                "wrongpath-tfree",
                "wrongpath-tfree-ok",
                {"xtmIssued": "0", "xtmAccepted": "0", "xtmRetries": "0",
                 "xtmSquashed": "0"},
            ),
            (
                "wrong_path_tfence_desc_no_epoch_bump",
                "wrongpath-tfence-desc",
                "wrongpath-tfence-desc-ok",
                {"xtmIssued": "0", "xtmAccepted": "0", "xtmRetries": "0",
                 "xtmSquashed": "0"},
            ),
            (
                "accepted_launch_survives_younger_squash",
                "accepted-launch-younger-squash",
                "accepted-launch-younger-squash-ok",
                {"xtmIssued": "2", "xtmAccepted": "2", "xtmRetries": "0",
                 "xtmSquashed": "0"},
            ),
            (
                "accepted_talloc_survives_younger_squash",
                "accepted-talloc-younger-squash",
                "accepted-talloc-younger-squash-ok",
                {"xtmIssued": "1", "xtmAccepted": "1", "xtmRetries": "0"},
            ),
            (
                "lpu_pr1_retrylater_idempotent",
                "retry",
                "before-twait",
                {"xtmIssued": "[1-9][0-9]*", "xtmAccepted": "3",
                 "xtmRetries": "[1-9][0-9]*"},
            ),
        )
        for scenario, mode, output, stats in runtime_scenarios:
            block = function_call_block(text, "gem5_verify_config", scenario)
            if block is None:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "tests/gem5/lpu/test_pr1.py",
                    f"missing required PR1 runtime scenario {scenario}",
                )
                continue
            for marker in (mode, output, "--binary-args", "--max-tick"):
                if marker not in block:
                    add_failure(
                        failures,
                        "pr1-evidence",
                        "tests/gem5/lpu/test_pr1.py",
                        f"{scenario} missing runtime marker {marker}",
                    )
            for stat, value in stats.items():
                stat_marker = f'lpu_o3_stat("{stat}", "{value}")'
                if stat_marker not in block:
                    add_failure(
                        failures,
                        "pr1-evidence",
                        "tests/gem5/lpu/test_pr1.py",
                        f"{scenario} missing stat expectation {stat_marker}",
                    )

        if "_run_expected_syncfault_panic" not in text:
            add_failure(
                failures,
                "pr1-evidence",
                "tests/gem5/lpu/test_pr1.py",
                "missing PR1 syncfault custom verifier",
            )

    xtm_guest = repo_root / "tests" / "test-progs" / "lpu-xtm-pr1" / \
        "src" / "lpu-xtm-pr1.c"
    if xtm_guest.is_file():
        text = read_text(xtm_guest)
        for marker in ("wrongPathGateNumerator",
                       "wrongPathGateDenominator",
                       "youngerSquashGateNumerator",
                       "youngerSquashGateDenominator"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "tests/test-progs/lpu-xtm-pr1/src/lpu-xtm-pr1.c",
                    f"missing PR1 wrong-path delayed gate marker {marker}",
                )
        for func_name in ("runWrongPathTmmaLaunch", "runWrongPathTdma",
                          "runWrongPathTfree", "runWrongPathTfenceDesc"):
            marker = f"{func_name}(void)"
            start = text.find(marker)
            end = text.find("\nstatic int\nrun", start + len(marker))
            block = text[start:end if end != -1 else len(text)]
            if start == -1 or "wrongPathGateNumerator /" not in block:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "tests/test-progs/lpu-xtm-pr1/src/lpu-xtm-pr1.c",
                    f"{func_name} does not use the delayed wrong-path gate",
                )
        for func_name in ("runAcceptedLaunchYoungerSquash",
                          "runAcceptedTallocYoungerSquash",
                          "runAcceptedTfenceDescYoungerSquash"):
            marker = f"{func_name}(void)"
            start = text.find(marker)
            end = text.find("\nstatic int\nrun", start + len(marker))
            block = text[start:end if end != -1 else len(text)]
            if start == -1 or "youngerSquashGateNumerator /" not in block:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "tests/test-progs/lpu-xtm-pr1/src/lpu-xtm-pr1.c",
                    f"{func_name} does not use the delayed younger gate",
                )

    if paths["src/lpu/o3/LpuO3Bridge.hh"]:
        text = read_text(paths["src/lpu/o3/LpuO3Bridge.hh"])
        for marker in ("squashYoungerThan", "notifyDynInstExecuted",
                       "XtmAttemptRecord", "acceptedResponses"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/o3/LpuO3Bridge.hh",
                    f"missing PR1 bridge state/hook marker {marker}",
                )

    if paths["src/lpu/o3/LpuO3Bridge.cc"]:
        text = read_text(paths["src/lpu/o3/LpuO3Bridge.cc"])
        for marker in ("LpuO3Bridge::squashYoungerThan",
                       "LpuO3Bridge::notifyDynInstExecuted",
                       "recordAttempt",
                       "recordRetry",
                       "recordAccepted",
                       "eraseRobKey",
                       "squashed_xtm",
                       "recordPreAcceptSquash",
                       "acceptedResponses"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/lpu/o3/LpuO3Bridge.cc",
                    f"missing PR1 bridge implementation marker {marker}",
                )

    commit_cc = repo_root / "src" / "cpu" / "o3" / "commit.cc"
    if commit_cc.is_file():
        text = read_text(commit_cc)
        for marker in ("countXtmYoungerThan", "squashed_xtm",
                       "squashXtmYoungerThan"):
            if marker not in text:
                add_failure(
                    failures,
                    "pr1-evidence",
                    "src/cpu/o3/commit.cc",
                    f"missing PR1 squash-count marker {marker}",
                )


def validate_pr2_completion_table(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/common/LpuTypes.hh",
        "src/lpu/common/LpuClockedModule.hh",
        "src/lpu/common/LpuClockedModule.cc",
        "src/lpu/common/SConscript",
        "src/lpu/state/token.hh",
        "src/lpu/state/completion_table.hh",
        "src/lpu/state/completion_table.cc",
        "src/lpu/state/SConscript",
        "tests/gem5/lpu/test_pr2.py",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    common_sconscript = repo_root / "src" / "lpu" / "common" / "SConscript"
    if common_sconscript.is_file() and "LpuClockedModule.cc" not in read_text(common_sconscript):
        add_failure(
            failures,
            "pr2-evidence",
            "src/lpu/common/SConscript",
            "missing LpuClockedModule.cc source registration",
        )

    state_sconscript = repo_root / "src" / "lpu" / "state" / "SConscript"
    if state_sconscript.is_file() and "completion_table.cc" not in read_text(state_sconscript):
        add_failure(
            failures,
            "pr2-evidence",
            "src/lpu/state/SConscript",
            "missing completion_table.cc source registration",
        )

    token_hh = repo_root / "src" / "lpu" / "state" / "token.hh"
    if token_hh.is_file():
        text = read_text(token_hh)
        for marker in (
            "enum class CompletionEngine",
            "struct TokenBits",
            "encodeToken",
            "decodeToken",
            "slot",
            "epoch",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/state/token.hh",
                    f"missing token encoding marker {marker}",
                )

    table_hh = repo_root / "src" / "lpu" / "state" / "completion_table.hh"
    if table_hh.is_file():
        text = read_text(table_hh)
        for marker in (
            "class CompletionTable",
            "reserveAccept",
            "commitAccept",
            "abortAccept",
            "tryUpdate",
            "query",
            "wait",
            "tryRecycleObserved",
            "peekToken",
            "TerrMirrorEvent",
            "serialize",
            "unserialize",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/state/completion_table.hh",
                    f"missing CompletionTable interface marker {marker}",
                )

    table_cc = repo_root / "src" / "lpu" / "state" / "completion_table.cc"
    if table_cc.is_file():
        text = read_text(table_cc)
        for marker in (
            "ReservedNonVisible",
            "AllocatedBusy",
            "VisDoneDoneOk",
            "VisDoneDoneErr",
            "CommitBundle",
            "pendingCommit",
            "ensureCommitBundle",
            "CompletionTable::evaluate",
            "CompletionTable::commitTick",
            "bumpSlotEpoch",
            "terrMirrorQueue",
            "terrMirrorSuppressed",
            "terrStickyTids",
            "hasPendingCommitAccept",
            "hasPendingAbortAccept",
            "completionSlotState",
            "completionFreeFifo",
            "seenFree",
            "checkpoint slot zero",
            "invalid epoch/engine",
            "StaleToken",
            "resourceMask",
            "visibilityReleaseMask",
            "reuseReleaseMask",
            "ResourceReleaseRecord",
            "ReleaseGateClass",
            "releaseRecordsCover",
            "clearReleaseRecords",
            "completionSlotReleaseRecordCount",
            "completionReleaseRecordOwner",
            "completionReleaseRecordGate",
            "completionSlotVisibilityReleaseMask",
            "completionSlotReuseReleaseMask",
            "completionSlotContextId",
            "hasSerializableLiveState",
            "hasTerrMirrorEventForThread",
            "hasTerrStickyForThread",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/state/completion_table.cc",
                    f"missing CompletionTable behavior marker {marker}",
                )
        if not re.search(
            r"CompletionTable::commitTick.*?buildWorkingState\(\).*?slots\s*=\s*state\.slots",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/state/completion_table.cc",
                "commitTick must publish the staged CompletionTable slot bundle",
            )
        if not re.search(
            r"CompletionTable::query.*?findLiveSlot.*?markObserved",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/state/completion_table.cc",
                "terminal query must stage observation rather than mutate live state directly",
            )
        if not re.search(
            r"CompletionTable::applyAbortIntent.*?bumpSlotEpoch\(slot\).*?"
            r"returnSlotToFree",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/state/completion_table.cc",
                "abortAccept must bump the slot epoch before free-list reuse",
            )
        if not re.search(
            r"CompletionTable::applyRecycleIntent.*?bumpSlotEpoch\(\*slot\)"
            r".*?returnSlotToFree",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/state/completion_table.cc",
                "tryRecycleObserved must bump the slot epoch before reuse",
            )
        if "slot.epoch == 0" not in text:
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/state/completion_table.cc",
                "epoch bump must skip epoch zero because token epoch zero is invalid",
            )
        for marker, detail in (
            (
                "req.tokenFlags != 0",
                "reserveAccept must reject reserved nonzero token flags",
            ),
            (
                "reserveRequestMatchesSlot",
                "duplicate reserveAccept must validate and return the original reservation",
            ),
            (
                "req.acceptId != slot.acceptId",
                "commit/abort must validate acceptId against the reserved slot",
            ),
            (
                "!(req.robKey == slot.robKey)",
                "commit/abort must validate robKey against the reserved slot",
            ),
            (
                "tokenMatchesHeader",
                "token APIs must reject foreign-thread/context token use",
            ),
            (
                "canApplyUpdate",
                "CompletionTable updates must reject illegal terminal transitions",
            ),
            (
                "completionEpochWrapBlocked",
                "epoch wrap must enter a drain-required serialized state",
            ),
            (
                "slot.state == SlotState::ReservedNonVisible",
                "drain must block on non-serializable provisional slots",
            ),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/state/completion_table.cc",
                    detail,
                )

    lpu_hh = repo_root / "src" / "lpu" / "LPUTile.hh"
    if lpu_hh.is_file():
        text = read_text(lpu_hh)
        for marker, detail in (
            (
                "std::unique_ptr<CompletionTable>",
                "missing LPUTile CompletionTable ownership",
            ),
            (
                "std::unique_ptr<TensorFrontEnd>",
                "missing LPUTile TensorFrontEnd ownership",
            ),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/LPUTile.hh",
                    detail,
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<CompletionTable>",
            "completionTable->drain()",
            "completionTable->serialize(cp)",
            "completionTable->unserialize(cp)",
            "completionTable->evaluate()",
            "completionTable->commitTick()",
            "std::make_unique<TensorFrontEnd>",
            "scheduleTickIfNeeded",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile CompletionTable hook {marker}",
                )

    tfe_hh = repo_root / "src" / "lpu" / "frontend" / "TensorFrontEnd.hh"
    if tfe_hh.is_file():
        text = read_text(tfe_hh)
        for marker in (
            "class TensorFrontEnd",
            "TensorFrontEndTcpReq",
            "O3Payload",
            "TensorFrontEndAcceptResp",
            "TfeAcceptBundle",
            "TcpQueueReservation",
            "CompletionReservation",
            "TfeReservationState",
            "acceptTcp",
            "finalizePublishedTcp",
            "pendingTcpPublishes",
            "freeTcpQueueSlots",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/frontend/TensorFrontEnd.hh",
                    f"missing TensorFrontEnd interface marker {marker}",
                )
    else:
        add_failure(
            failures,
            "pr2-evidence",
            "src/lpu/frontend/TensorFrontEnd.hh",
            "missing TensorFrontEnd owner header",
        )

    tfe_sconscript = repo_root / "src" / "lpu" / "frontend" / "SConscript"
    if tfe_sconscript.is_file():
        text = read_text(tfe_sconscript)
        if "Source('TensorFrontEnd.cc')" not in text:
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/frontend/SConscript",
                "missing TensorFrontEnd source build rule",
            )
    else:
        add_failure(
            failures,
            "pr2-evidence",
            "src/lpu/frontend/SConscript",
            "missing TensorFrontEnd frontend SConscript",
        )

    root_sconstruct = repo_root / "SConstruct"
    if root_sconstruct.is_file():
        text = read_text(root_sconstruct)
        if "SConscript('src/SConscript'" not in text:
            add_failure(
                failures,
                "pr2-evidence",
                "SConstruct",
                "missing root handoff into src/SConscript",
            )
    else:
        add_failure(
            failures,
            "pr2-evidence",
            "SConstruct",
            "missing gem5 root SConstruct",
        )

    src_sconscript = repo_root / "src" / "SConscript"
    if src_sconscript.is_file():
        text = read_text(src_sconscript)
        for marker in (
            "os.walk(base_dir",
            "if 'SConscript' in files:",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/SConscript",
                    f"missing recursive build-graph marker {marker}",
                )
    else:
        add_failure(
            failures,
            "pr2-evidence",
            "src/SConscript",
            "missing src build-graph root SConscript",
        )

    tfe_cc = repo_root / "src" / "lpu" / "frontend" / "TensorFrontEnd.cc"
    if tfe_cc.is_file():
        text = read_text(tfe_cc)
        for marker in (
            "completionTable.reserveAccept",
            "completionTable.commitAccept",
            "completionTable.abortAccept",
            "reserveTcpQueue",
            "commitTcpQueueReservation",
            "releaseTcpQueueReservation",
            "abortTcpQueueReservation",
            "LpuBackpressureClass::QueueFull",
            "bundle.downstreamReservationsCommitted()",
            "T5 commits typed TCP queue accept bundle",
            "pendingTcpPublishes.push_back",
            "completionTable.peekToken",
            "scheduler.reserveQueue",
            "scheduler.releaseAfterTokenPublish",
            "releaseTcpQueueReservation",
            "pendingTcpPublishes.erase",
            "TensorFrontEnd::serialize",
            "TensorFrontEnd::unserialize",
            "tfePendingCompletionVisibilityReleaseMask",
            "tfePendingCompletionReuseReleaseMask",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/frontend/TensorFrontEnd.cc",
                    f"missing TensorFrontEnd accept-bundle marker {marker}",
                )
    else:
        add_failure(
            failures,
            "pr2-evidence",
            "src/lpu/frontend/TensorFrontEnd.cc",
            "missing TensorFrontEnd owner source",
        )

    bridge_cc = repo_root / "src" / "lpu" / "o3" / "LpuO3Bridge.cc"
    if bridge_cc.is_file():
        text = read_text(bridge_cc)
        for marker in (
            "CompletionReserveReq",
            "reserveAccept",
            "commitAccept",
            "tryUpdate",
            "tryRecycleObserved",
            "Pr2HarnessMode",
            "CompletionQueryReq",
            "CompletionWaitReq",
            "CompletionEngine::Tcp",
            "Token{static_cast<uint64_t>(cmd.rs1)}",
            "tqueryStatusWord",
            "tqueryErrcodeShift",
            "pr2HarnessMode(cmd.rs1)",
            "tfeStallReason",
            "tensorFrontEnd->acceptTcp",
            "tensorFrontEnd->finalizePublishedTcp",
            "owner.processTick()",
            "acceptTcpReservationForPr2Harness",
            "makeReleaseUpdateReq",
            "VisibilityReleaseBlocksTerminal",
            "ForeignContextRejected",
            "ForeignTidRejectedToken",
            "TerrOwnerFromAcceptedSlot",
            "SplitReleaseLedger",
            "GuestObserveReleaseDoneOk",
            "GuestObserveReleaseDoneErr",
            "GuestReleaseReuse",
            "GuestVisibilityBlockedToken",
            "GuestVisibilityReleaseDoneOk",
            "LpuO3Bridge::serialize",
            "LpuO3Bridge::unserialize",
            "o3BridgePr2GuestReleaseTokenCount",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "src/lpu/o3/LpuO3Bridge.cc",
                    f"missing bridge CompletionTable marker {marker}",
                )
        if not re.search(
            r"case XtmOpcode::Tcp:.*?pr2HarnessMode.*?"
            r"tensorFrontEnd->acceptTcp",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/o3/LpuO3Bridge.cc",
                "normal tcp path must route through TensorFrontEnd owner",
            )
        if "synthetic token" in text:
            add_failure(
                failures,
                "pr2-evidence",
                "src/lpu/o3/LpuO3Bridge.cc",
                "PR2 bridge must not return the PR1 synthetic token",
            )

    pr2_test = repo_root / "tests" / "gem5" / "lpu" / "test_pr2.py"
    if pr2_test.is_file():
        text = read_text(pr2_test)
        for marker in (
            "lpu_pr2_tquery_busy_real_token",
            'lpu_completion_stat("reserveAccepted", "1")',
            'lpu_completion_stat("tokensCommitted", "1")',
            'lpu_completion_stat("queryBusy", "1")',
            'lpu_completion_stat("staleTokenRejects", "0")',
            "lpu_pr2_tquery_invalid_stale_token_fault",
            "lpu_pr2_provisional_token_invisible_fault",
            "lpu_pr2_same_cycle_reserve_abort_reuse",
            "lpu_pr2_done_ok_observe_recycle",
            "lpu_pr2_exec_done_remains_busy",
            "lpu_pr2_done_err_stable_no_o3_squash",
            "lpu_pr2_done_err_repeated_terminal_query_stable",
            "lpu_pr2_release_gated_reuse",
            "lpu_pr2_observe_then_release_reuse",
            "lpu_pr2_done_err_observe_then_release_reuse",
            "lpu_pr2_visibility_release_blocks_terminal",
            "lpu_pr2_foreign_context_rejected_without_mutation",
            "lpu_pr2_foreign_tid_rejected_without_mutation",
            "lpu_pr2_foreign_release_owner_rejected_without_recycle",
            "lpu_pr2_terr_owner_from_accepted_slot",
            "lpu_pr2_split_release_ledger_keeps_reuse_blocked",
            "lpu_pr2_checkpoint_live_token_resume",
            "lpu_pr2_observe_release_reuse_stale_old_token_fault",
            "lpu_pr2_direct_vis_done_ok_rejected",
            "lpu_pr2_repeated_terminal_query_collapse",
            "lpu_pr2_commit_without_downstream_ack_rejected",
            "lpu_pr2_commit_then_abort_conflict_rejected",
            "lpu_pr2_abort_then_commit_conflict_rejected",
            "lpu_pr2_completion_table_source_contract",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "tests/gem5/lpu/test_pr2.py",
                    f"missing PR2 runtime evidence marker {marker}",
                )

    xtm_guest = repo_root / "tests" / "test-progs" / "lpu-xtm-pr1" / \
        "src" / "lpu-xtm-pr1.c"
    if xtm_guest.is_file():
        text = read_text(xtm_guest)
        for marker in (
            "query-invalid",
            "reserve-abort",
            "reserve-abort-query-invalid",
            "done-ok",
            "exec-done-busy",
            "done-err",
            "done-err-repeated-terminal-query",
            "PR2_ERRCODE_ASYNC_RUNTIME_FAULT",
            "release-gated",
            "observe-then-release-reuse",
            "done-err-observe-then-release-reuse",
            "observe-release-reuse-stale-fault",
            "visibility-release-blocks-terminal",
            "foreign-context-rejected",
            "foreign-tid-rejected",
            "foreign-release-owner-rejected",
            "terr-owner-from-accepted-slot",
            "split-release-ledger",
            "checkpoint-live-token-resume",
            "direct-vis-done-ok",
            "repeated-terminal-query",
            "missing-downstream-ack",
            "commit-then-abort",
            "abort-then-commit",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr2-evidence",
                    "tests/test-progs/lpu-xtm-pr1/src/lpu-xtm-pr1.c",
                    f"missing PR2 guest mode {marker}",
                )


def validate_pr4_taddr_table(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/state/taddr_table.hh",
        "src/lpu/state/taddr_table.cc",
        "src/lpu/state/SConscript",
        "tests/gem5/lpu/test_pr4.py",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    state_sconscript = repo_root / "src" / "lpu" / "state" / "SConscript"
    if state_sconscript.is_file() and "taddr_table.cc" not in read_text(state_sconscript):
        add_failure(
            failures,
            "pr4-evidence",
            "src/lpu/state/SConscript",
            "missing taddr_table.cc source registration",
        )

    table_hh = repo_root / "src" / "lpu" / "state" / "taddr_table.hh"
    if table_hh.is_file():
        text = read_text(table_hh)
        for marker in (
            "class TAddrTable",
            "struct TAddrBits",
            "encodeTAddr",
            "decodeTAddr",
            "tryAllocAtRobHead",
            "tryFreeAtRobHead",
            "lookup",
            "tryAcquireRefs",
            "commitAccept",
            "abortAccept",
            "tryReleaseRefs",
            "TAddrEntry",
            "freeLock",
            "protectionGeneration",
            "bytesByClass",
            "bytesByPlacementGroup",
            "serialize",
            "unserialize",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "src/lpu/state/taddr_table.hh",
                    f"missing TAddrTable interface marker {marker}",
                )

    table_cc = repo_root / "src" / "lpu" / "state" / "taddr_table.cc"
    if table_cc.is_file():
        text = read_text(table_cc)
        for marker in (
            "TAddrTable::tryAllocAtRobHead",
            "TAddrTable::tryFreeAtRobHead",
            "TAddrTable::lookup",
            "TAddrTable::tryAcquireRefs",
            "TAddrTable::commitAccept",
            "TAddrTable::tryReleaseRefs",
            "allocationQuantumBytes",
            "windowBytes",
            "taddrKind",
            "findFreeRange",
            "bumpEntryEpoch",
            "returnSlotToFree",
            "lookupInEntries",
            "BoundsFault",
            "ProtectionFault",
            "StaleTAddr",
            "parityValid",
            "taddrEntryRefcnt",
            "taddrFreeFifo",
            "taddrEpochWrapBlocked",
            "seenFree",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "src/lpu/state/taddr_table.cc",
                    f"missing TAddrTable behavior marker {marker}",
                )
        if not re.search(
            r"encodeTAddr.*?slot.*?epoch.*?classTag.*?kind",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr4-evidence",
                "src/lpu/state/taddr_table.cc",
                "TAddr encoding must include slot, epoch, class tag, and kind",
            )
        if not re.search(
            r"tryFreeAtRobHead.*?refcnt.*?freeLock",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr4-evidence",
                "src/lpu/state/taddr_table.cc",
                "tfree must reject live refcount or free-locked handles",
            )

    lpu_hh = repo_root / "src" / "lpu" / "LPUTile.hh"
    if lpu_hh.is_file() and "std::unique_ptr<TAddrTable>" not in read_text(lpu_hh):
        add_failure(
            failures,
            "pr4-evidence",
            "src/lpu/LPUTile.hh",
            "missing LPUTile TAddrTable ownership",
        )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<TAddrTable>",
            "taddrTable->drain()",
            "taddrTable->serialize(cp)",
            "taddrTable->unserialize(cp)",
            "taddrTable->evaluate()",
            "taddrTable->commitTick()",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile TAddrTable hook {marker}",
                )

    bridge_cc = repo_root / "src" / "lpu" / "o3" / "LpuO3Bridge.cc"
    if bridge_cc.is_file():
        text = read_text(bridge_cc)
        for marker in (
            "TAddrAllocReq",
            "tryAllocAtRobHead",
            "TAddrFreeReq",
            "tryFreeAtRobHead",
            "XtmOpcode::Talloc",
            "XtmOpcode::Tfree",
            "TAddrAllocatorBusy",
            "TAddrRefcountUnavailable",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "src/lpu/o3/LpuO3Bridge.cc",
                    f"missing bridge TAddrTable marker {marker}",
                )

    pr4_test = repo_root / "tests" / "gem5" / "lpu" / "test_pr4.py"
    if pr4_test.is_file():
        text = read_text(pr4_test)
        for marker in (
            "lpu_pr4_taddr_alloc_free_lifecycle",
            "lpu_pr4_taddr_class_tag_and_placement",
            "lpu_pr4_taddr_precise_faults",
            "lpu_pr4_stale_tfree_precise_fault",
            "lpu_pr4_malformed_talloc_precise_fault",
            'lpu_taddr_stat("allocAccepted", allocs)',
            'lpu_taddr_stat("freeAccepted", frees)',
            "_assert_pr4_static_evidence",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "tests/gem5/lpu/test_pr4.py",
                    f"missing PR4 runtime evidence marker {marker}",
                )

    xtm_guest = repo_root / "tests" / "test-progs" / "lpu-xtm-pr1" / \
        "src" / "lpu-xtm-pr1.c"
    if xtm_guest.is_file():
        text = read_text(xtm_guest)
        for marker in (
            "pr4-taddr-alloc-free-reuse",
            "pr4-taddr-class-placement",
            "pr4-stale-tfree",
            "pr4-malformed-talloc",
            "TADDR_KIND_V12",
            "TADDR_SLOT_MASK",
            "TADDR_EPOCH_MASK",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr4-evidence",
                    "tests/test-progs/lpu-xtm-pr1/src/lpu-xtm-pr1.c",
                    f"missing PR4 guest mode {marker}",
                )


def validate_pr5_smem_subsystem(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/mem/SmemSubsystem.hh",
        "src/lpu/mem/SmemSubsystem.cc",
        "src/lpu/mem/SConscript",
        "src/lpu/mem/SmemSubsystem.test.cc",
        "tests/gem5/lpu/test_pr5.py",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    mem_sconscript = repo_root / "src" / "lpu" / "mem" / "SConscript"
    if mem_sconscript.is_file():
        text = read_text(mem_sconscript)
        for marker, detail in (
            ("SmemSubsystem.cc", "missing SmemSubsystem.cc source registration"),
            ("GTest('smem_subsystem.test'", "missing SMEM GTest target"),
            ("SmemSubsystem.test.cc", "missing SMEM GTest source registration"),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "src/lpu/mem/SConscript",
                    detail,
                )

    smem_hh = repo_root / "src" / "lpu" / "mem" / "SmemSubsystem.hh"
    if smem_hh.is_file():
        text = read_text(smem_hh)
        for marker in (
            "enum class SramOp",
            "enum class SramClientId",
            "struct LayoutRow",
            "struct BytePayload256",
            "struct SramPortReq",
            "struct SramPortResp",
            "struct SramSpanProjection",
            "SramAdmission tryAcceptInternal",
            "std::optional<SramPortResp> takeResp",
            "smemLinearLayoutRow",
            "smemPower2Xor16LayoutRow",
            "smemChunkPhase12LayoutRow",
            "reqRejectsByReason",
            "bytesReadByClient",
            "bytesWrittenByClient",
            "descriptorFetchBytes",
            "tfenceDescDrains",
            "traceSeq",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "src/lpu/mem/SmemSubsystem.hh",
                    f"missing SMEM interface marker {marker}",
                )
        forbidden = (
            "byteMask",
            "byte_mask",
            "callerBankGroup",
            "bank_group_id",
            "readModifyWrite",
            "read_modify_write",
            "clientPriority",
            "priority",
        )
        req_match = re.search(
            r"struct\s+SramPortReq\s*\{(?P<body>.*?)^\};",
            text,
            re.MULTILINE | re.DOTALL,
        )
        if not req_match:
            add_failure(
                failures,
                "pr5-evidence",
                "src/lpu/mem/SmemSubsystem.hh",
                "missing SramPortReq body for field audit",
            )
        else:
            body = req_match.group("body")
            for marker in forbidden:
                if marker in body:
                    add_failure(
                        failures,
                        "pr5-evidence",
                        "src/lpu/mem/SmemSubsystem.hh",
                        f"SramPortReq exposes forbidden field {marker}",
                    )

    smem_cc = repo_root / "src" / "lpu" / "mem" / "SmemSubsystem.cc"
    if smem_cc.is_file():
        text = read_text(smem_cc)
        for marker in (
            "SmemSubsystem::tryAcceptInternal",
            "SmemSubsystem::projectRequest",
            "SmemSubsystem::projectByte",
            "SmemSubsystem::commitWrite",
            "SmemSubsystem::makeResponse",
            "SmemSubsystem::readDescriptor",
            "SmemSubsystem::beginTfenceDesc",
            "LayoutInvalid",
            "BoundsFault",
            "SameCycleSameBankGroup",
            "smemLinearLayoutRow",
            "smemPower2Xor16LayoutRow",
            "smemChunkPhase12LayoutRow",
            "bankGroupBytes",
            "bankWordBytes",
            "SERIALIZE_CONTAINER(bytes)",
            "smemRespProjectionAddr",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "src/lpu/mem/SmemSubsystem.cc",
                    f"missing SMEM behavior marker {marker}",
                )
        if not re.search(
            r"projectByte.*?Power2Xor16.*?row16.*?col_chunk.*?physical_bank",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr5-evidence",
                "src/lpu/mem/SmemSubsystem.cc",
                "missing power2_xor16 projection formula",
            )
        if not re.search(
            r"projectByte.*?ChunkPhase12.*?row_phase_12.*?chunk_phase_12",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr5-evidence",
                "src/lpu/mem/SmemSubsystem.cc",
                "missing chunk_phase_12 projection formula",
            )

    smem_test = repo_root / "src" / "lpu" / "mem" / "SmemSubsystem.test.cc"
    if smem_test.is_file():
        text = read_text(smem_test)
        for marker in (
            "ProfileGeometry2Bg",
            "SramReqFieldAudit",
            "LinearProjectionReadWrite",
            "LayoutInvalidRejectNoFifo",
            "BoundsRejectNoFifo",
            "SameBankGroupReplay",
            "MultiBankGroupHomeFifoSlow",
            "CheckpointRestoresStableResponseOnce",
            "RightRowChunkSwizzledProjection",
            "smemPower2Xor16LayoutRow",
            "smemChunkPhase12LayoutRow",
            "SramReplayReason::SameCycleSameBankGroup",
            "SramRejectReason::LayoutInvalid",
            "SramRejectReason::BoundsFault",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "src/lpu/mem/SmemSubsystem.test.cc",
                    f"missing SMEM unit-test marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<SmemSubsystem>",
            "smemSubsystem->hasPendingCommit()",
            "smemSubsystem->evaluate()",
            "smemSubsystem->commitTick()",
            "smemSubsystem->serialize(cp)",
            "smemSubsystem->unserialize(cp)",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile SMEM hook {marker}",
                )

    pr5_test = repo_root / "tests" / "gem5" / "lpu" / "test_pr5.py"
    if pr5_test.is_file():
        text = read_text(pr5_test)
        for marker in (
            "lpu_pr5_smem_cpu_store_tfence_descriptor_fetch",
            "lpu_pr5_smem_descriptor_mutation_after_accept",
            "lpu_smem_stat",
            "system.lpu.smemLocal.reqAccepts",
            "system.lpu.smemLocal.respDoneOk",
            "system.lpu.smemLocal.bytesReadByClient::CpuLoadStore",
            "system.lpu.smemLocal.bytesWrittenByClient::CpuLoadStore",
            "system.lpu.smemLocal.descriptorFetchBytes",
            "system.lpu.smemLocal.tfenceDescDrains",
            "_assert_pr5_static_evidence",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr5-evidence",
                    "tests/gem5/lpu/test_pr5.py",
                    f"missing PR5 runtime evidence marker {marker}",
                )


def validate_pr6_tmem_subsystem(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/mem/TmemSubsystem.hh",
        "src/lpu/mem/TmemSubsystem.cc",
        "src/lpu/mem/SConscript",
        "src/lpu/mem/TmemSubsystem.test.cc",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    mem_sconscript = repo_root / "src" / "lpu" / "mem" / "SConscript"
    if mem_sconscript.is_file():
        text = read_text(mem_sconscript)
        for marker, detail in (
            ("TmemSubsystem.cc", "missing TmemSubsystem.cc source registration"),
            ("GTest('tmem_subsystem.test'", "missing TMEM GTest target"),
            ("TmemSubsystem.test.cc", "missing TMEM GTest source registration"),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr6-evidence",
                    "src/lpu/mem/SConscript",
                    detail,
                )

    tmem_hh = repo_root / "src" / "lpu" / "mem" / "TmemSubsystem.hh"
    if tmem_hh.is_file():
        text = read_text(tmem_hh)
        for marker in (
            "enum class TmemClientId",
            "enum class TmemOp",
            "enum class TmemAccessKind",
            "struct ResolvedTmemRange",
            "struct TmemResolvedReq",
            "struct TmemDecode",
            "struct TmemSpanProjection",
            "struct TmemAdmission",
            "struct TmemAccessResp",
            "struct TmemResultSubphaseReq",
            "tmemLinearLayoutRow",
            "tmemResultCDLinearLayoutRow",
            "tryAccept(const TmemAccessReq",
            "tryAcceptResolved",
            "reserveResultSubphase",
            "std::optional<TmemAccessResp> takeResp",
            "bytesByGroupDirection",
            "dualLaneGrants",
            "cFillBytes",
            "dDrainBytes",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr6-evidence",
                    "src/lpu/mem/TmemSubsystem.hh",
                    f"missing TMEM interface marker {marker}",
                )

    tmem_cc = repo_root / "src" / "lpu" / "mem" / "TmemSubsystem.cc"
    if tmem_cc.is_file():
        text = read_text(tmem_cc)
        for marker in (
            "TmemSubsystem::tryAccept",
            "TmemSubsystem::tryAcceptResolved",
            "TmemSubsystem::reserveResultSubphase",
            "TmemSubsystem::projectRequest",
            "TmemSubsystem::decodeByte",
            "TmemSubsystem::commitWrite",
            "TmemSubsystem::makeResponse",
            "TmemSubsystem::makeErrorResponse",
            "decodedGroupBytes",
            "bankWordBytes",
            "serviceLanesPerGroup",
            "respDoneErr",
            "TmemReplayReason::LocalBankOverlap",
            "TmemReplayReason::ReadWriteSubphaseConflict",
            "TmemReplayReason::SchedulePhaseMismatch",
            "TmemReplayReason::ResultSubphaseBusy",
            "SERIALIZE_CONTAINER(bytes)",
            "tmemRespProjectionAddr",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr6-evidence",
                    "src/lpu/mem/TmemSubsystem.cc",
                    f"missing TMEM behavior marker {marker}",
                )
        if not re.search(
            r"decodeByte.*?normalized_addr\s*>>\s*16.*?0x3.*?"
            r"group_offset.*?>>\s*8.*?0x1.*?bankInGroup.*?>>\s*5.*?0xf",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr6-evidence",
                "src/lpu/mem/TmemSubsystem.cc",
                "missing TMEM high-bit group/lane/bank decode formula",
            )
        if not re.search(
            r"grant\.op\s*!=\s*req\.op.*?"
            r"ReadWriteSubphaseConflict.*?"
            r"grant\.schedulePhase\s*!=\s*projection\.schedulePhase.*?"
            r"SchedulePhaseMismatch.*?"
            r"grant\.bankMask\s*&\s*projection\.bankMask.*?"
            r"LocalBankOverlap",
            text,
            re.DOTALL,
        ):
            add_failure(
                failures,
                "pr6-evidence",
                "src/lpu/mem/TmemSubsystem.cc",
                "missing dual-lane same-direction/phase/disjoint-bank rules",
            )

    tmem_test = repo_root / "src" / "lpu" / "mem" / "TmemSubsystem.test.cc"
    if tmem_test.is_file():
        text = read_text(tmem_test)
        for marker in (
            "ProfileGeometry4Bg",
            "SramReqFieldAudit",
            "TaddrLookupDecodeIgnoresHints",
            "LinearProjectionReadWrite",
            "DualLaneSamePhaseGrant",
            "DualLaneDirectionMismatchReplay",
            "DualLaneSchedulePhaseMismatchReplay",
            "LocalBankOverlapReplay",
            "BoundsFaultNoMutation",
            "ResultSubphaseReservation",
            "ResultCDServiceEnvelope512B",
            "ProtectionFaultLayering",
            "CheckpointRestoresStableResponseOnce",
            "LpuStatus::DoneErr",
            "TmemReplayReason::LocalBankOverlap",
            "TmemReplayReason::ReadWriteSubphaseConflict",
            "TmemReplayReason::SchedulePhaseMismatch",
            "TmemReplayReason::ResultSubphaseBusy",
            "TmemRejectReason::BoundsFault",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr6-evidence",
                    "src/lpu/mem/TmemSubsystem.test.cc",
                    f"missing TMEM unit-test marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<TmemSubsystem>",
            "tmemSubsystem->hasPendingCommit()",
            "tmemSubsystem->evaluate()",
            "tmemSubsystem->commitTick()",
            "tmemSubsystem->serialize(cp)",
            "tmemSubsystem->unserialize(cp)",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr6-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile TMEM hook {marker}",
                )


def validate_pr7_range_scoreboard(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/state/range_scoreboard.hh",
        "src/lpu/state/range_scoreboard.cc",
        "src/lpu/state/range_scoreboard.test.cc",
        "src/lpu/state/SConscript",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    state_sconscript = repo_root / "src" / "lpu" / "state" / "SConscript"
    if state_sconscript.is_file():
        text = read_text(state_sconscript)
        for marker, detail in (
            ("range_scoreboard.cc", "missing RangeScoreboard source registration"),
            ("GTest('range_scoreboard.test'", "missing RangeScoreboard GTest target"),
            ("range_scoreboard.test.cc", "missing RangeScoreboard GTest source registration"),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/state/SConscript",
                    detail,
                )

    range_hh = repo_root / "src" / "lpu" / "state" / "range_scoreboard.hh"
    if range_hh.is_file():
        text = read_text(range_hh)
        for marker in (
            "enum class TensorRangeSpace",
            "enum class RangeAccess",
            "enum class RangeHazardKind",
            "struct TensorRange",
            "struct RangeReservation",
            "struct RangeAcquireReq",
            "struct RangeCommitAcceptReq",
            "struct RangeReleaseReq",
            "struct RangeConflict",
            "class RangeScoreboard",
            "tryAcquire",
            "commitAccept",
            "abortAccept",
            "releaseOnVisDone",
            "markBypassVisible",
            "queryConflicts",
            "activeLocksBySpace",
            "waitCyclesByProducerEngine",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/state/range_scoreboard.hh",
                    f"missing RangeScoreboard interface marker {marker}",
                )

    range_cc = repo_root / "src" / "lpu" / "state" / "range_scoreboard.cc"
    if range_cc.is_file():
        text = read_text(range_cc)
        for marker in (
            "RangeScoreboard::tryAcquire",
            "RangeScoreboard::commitAccept",
            "RangeScoreboard::abortAccept",
            "RangeScoreboard::releaseOnVisDone",
            "RangeScoreboard::markBypassVisible",
            "RangeScoreboard::queryConflicts",
            "RangeScoreboard::classifyHazard",
            "RangeScoreboard::bypassAllows",
            "RangeHazardKind::RAW",
            "RangeHazardKind::WAR",
            "RangeHazardKind::WAW",
            "RangeHazardKind::SameOutputAccumulate",
            "tokenVisDone",
            "range_acquire",
            "range_release_vis_done",
            "rangeLockCount",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/state/range_scoreboard.cc",
                    f"missing RangeScoreboard behavior marker {marker}",
                )

    range_test = repo_root / "src" / "lpu" / "state" / "range_scoreboard.test.cc"
    if range_test.is_file():
        text = read_text(range_test)
        for marker in (
            "RawWarWawMatrix",
            "IndependentMmaOverlapsNoConflict",
            "ReleaseRequiresVisDone",
            "AbortPreservesAtomicAcquire",
            "AccumulateWaitsForVisibleOrBypass",
            "MalformedOverflowReject",
            "RangeHazardKind::RAW",
            "RangeHazardKind::WAR",
            "RangeHazardKind::WAW",
            "RangeHazardKind::SameOutputAccumulate",
            "tokenVisDone = false",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/state/range_scoreboard.test.cc",
                    f"missing RangeScoreboard unit-test marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<RangeScoreboard>",
            "rangeScoreboard->drain()",
            "rangeScoreboard->hasSerializableLiveState()",
            "rangeScoreboard->serialize(cp)",
            "rangeScoreboard->unserialize(cp)",
            "rangeScoreboard->evaluate()",
            "rangeScoreboard->commitTick()",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile RangeScoreboard hook {marker}",
                )


def validate_pr7_tensor_scheduler(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/sched/TensorScheduler.hh",
        "src/lpu/sched/TensorScheduler.cc",
        "src/lpu/sched/TensorScheduler.test.cc",
        "src/lpu/sched/SConscript",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    sched_sconscript = repo_root / "src" / "lpu" / "sched" / "SConscript"
    if sched_sconscript.is_file():
        text = read_text(sched_sconscript)
        for marker, detail in (
            ("TensorScheduler.cc", "missing TensorScheduler source registration"),
            ("GTest('tensor_scheduler.test'", "missing TensorScheduler GTest target"),
            ("TensorScheduler.test.cc", "missing TensorScheduler GTest source registration"),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/sched/SConscript",
                    detail,
                )

    sched_hh = repo_root / "src" / "lpu" / "sched" / "TensorScheduler.hh"
    if sched_hh.is_file():
        text = read_text(sched_hh)
        for marker in (
            "enum class TensorUopClass",
            "enum class GrantClass",
            "enum class SchedulerBlockReason",
            "struct NormalizedTensorUop",
            "struct ReplayRecord",
            "struct SchedulerGrant",
            "struct SchedulerQueueReserveReq",
            "struct SchedulerReleaseAfterPublishReq",
            "struct ReplayEvent",
            "struct EngineDoneEvent",
            "class TensorScheduler",
            "reserveQueue",
            "commitAccept",
            "releaseAfterTokenPublish",
            "abortAccept",
            "grantsForThisCycle",
            "reportReplay",
            "reportEngineDone",
            "queueDepthByClass",
            "grantsByClass",
            "blockedCyclesByReason",
            "replayByReason",
            "deadlockWatchdogResets",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/sched/TensorScheduler.hh",
                    f"missing TensorScheduler interface marker {marker}",
                )

    sched_cc = repo_root / "src" / "lpu" / "sched" / "TensorScheduler.cc"
    if sched_cc.is_file():
        text = read_text(sched_cc)
        for marker in (
            "TensorScheduler::reserveQueue",
            "TensorScheduler::commitAccept",
            "TensorScheduler::releaseAfterTokenPublish",
            "TensorScheduler::abortAccept",
            "TensorScheduler::grantsForThisCycle",
            "TensorScheduler::reportReplay",
            "TensorScheduler::reportEngineDone",
            "TensorScheduler::commitTick",
            "GrantClass::VisibilityDrain",
            "GrantClass::MmaArray",
            "GrantClass::ResultSubphase",
            "GrantClass::OperandRefill",
            "GrantClass::DmaIssue",
            "GrantClass::TcpIssue",
            "GrantClass::LdstIssue",
            "GrantClass::DescriptorFetch",
            "sched_grant",
            "sched_replay",
            "sched_visibility_drain",
            "sched_deadlock_probe",
            "schedQueueRecordCount",
            "schedReplayRecordCount",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/sched/TensorScheduler.cc",
                    f"missing TensorScheduler behavior marker {marker}",
                )

    sched_test = repo_root / "src" / "lpu" / "sched" / "TensorScheduler.test.cc"
    if sched_test.is_file():
        text = read_text(sched_test)
        for marker in (
            "SchedulerPriorityOrder",
            "SchedulerQueueReserveCommitAbort",
            "SchedulerHoldVsReplayIdentity",
            "SchedulerNoStateWriteInEvaluate",
            "SchedulerResourceBundleAllOrNone",
            "SchedulerReplayReasonPassthrough",
            "GrantClass::VisibilityDrain",
            "GrantClass::MmaArray",
            "SchedulerBlockReason::RangeHazard",
            "SchedulerBlockReason::TmemDecodedGroupCredit",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/sched/TensorScheduler.test.cc",
                    f"missing TensorScheduler unit-test marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<TensorScheduler>",
            "tensorScheduler->drain()",
            "tensorScheduler->hasSerializableLiveState()",
            "tensorScheduler->serialize(cp)",
            "tensorScheduler->unserialize(cp)",
            "tensorScheduler->evaluate()",
            "tensorScheduler->commitTick()",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr7-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile TensorScheduler hook {marker}",
                )


def validate_pr8_reg_group_scoreboard(repo_root: Path, failures) -> None:
    required = (
        "src/lpu/state/reg_group_scoreboard.hh",
        "src/lpu/state/reg_group_scoreboard.cc",
        "src/lpu/state/reg_group_scoreboard.test.cc",
        "src/lpu/o3/RvvLpuIssueGuard.hh",
        "src/lpu/o3/RvvLpuIssueGuard.cc",
        "src/lpu/state/SConscript",
        "src/lpu/SConscript",
    )
    for rel_path in required:
        require_file(repo_root, failures, rel_path)

    state_sconscript = repo_root / "src" / "lpu" / "state" / "SConscript"
    if state_sconscript.is_file():
        text = read_text(state_sconscript)
        for marker, detail in (
            ("reg_group_scoreboard.cc", "missing RegGroupScoreboard source registration"),
            ("GTest('reg_group_scoreboard.test'", "missing RegGroupScoreboard GTest target"),
            ("reg_group_scoreboard.test.cc", "missing RegGroupScoreboard GTest source registration"),
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/state/SConscript",
                    detail,
                )

    lpu_sconscript = repo_root / "src" / "lpu" / "SConscript"
    if lpu_sconscript.is_file():
        text = read_text(lpu_sconscript)
        if "o3/RvvLpuIssueGuard.cc" not in text:
            add_failure(
                failures,
                "pr8-evidence",
                "src/lpu/SConscript",
                "missing RVV issue guard source registration",
            )

    reg_hh = repo_root / "src" / "lpu" / "state" / "reg_group_scoreboard.hh"
    if reg_hh.is_file():
        text = read_text(reg_hh)
        for marker in (
            "enum class RegGroupState",
            "enum class RegGroupTensorOp",
            "enum class RvvAccessKind",
            "struct RegGroupMask",
            "struct TensorLdstRegSpec",
            "struct RvvRegAccessSpec",
            "struct RegGroupReservation",
            "struct RegGroupAcquireReq",
            "struct RvvIssueCheckReq",
            "struct RegGroupReleaseReq",
            "class RegGroupScoreboard",
            "tryAcquireTensor",
            "commitAccept",
            "abortAccept",
            "checkRvvIssue",
            "notifySourceCaptured",
            "notifyVrfWriteVisible",
            "releaseOnLdstVisDone",
            "computeTensorCoverage",
            "computeRvvCoverage",
            "rvvIssueStallMask",
            "rvvIssueStallLmul",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/state/reg_group_scoreboard.hh",
                    f"missing RegGroupScoreboard interface marker {marker}",
                )

    reg_cc = repo_root / "src" / "lpu" / "state" / "reg_group_scoreboard.cc"
    if reg_cc.is_file():
        text = read_text(reg_cc)
        for marker in (
            "RegGroupScoreboard::tryAcquireTensor",
            "RegGroupScoreboard::commitAccept",
            "RegGroupScoreboard::checkRvvIssue",
            "RegGroupScoreboard::notifySourceCaptured",
            "RegGroupScoreboard::notifyVrfWriteVisible",
            "RegGroupScoreboard::releaseOnLdstVisDone",
            "RegGroupScoreboard::computeTensorCoverage",
            "RegGroupScoreboard::computeRvvCoverage",
            "RegGroupState::PendingTensorDst",
            "RegGroupState::PendingTensorSrc",
            "RegGroupState::TensorSrcCaptured",
            "vm",
            "vlmul",
            "reggroup_rvv_issue_stall",
            "reggroup_source_captured",
            "reggroup_vrf_write_visible",
            "reggroup_release",
            "regGroupLockCount",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/state/reg_group_scoreboard.cc",
                    f"missing RegGroupScoreboard behavior marker {marker}",
                )

    reg_test = repo_root / "src" / "lpu" / "state" / "reg_group_scoreboard.test.cc"
    if reg_test.is_file():
        text = read_text(reg_test)
        for marker in (
            "TensorCoverageVbaseAlignment",
            "TensorLdstIgnoresCurrentVtype",
            "StateTransitions",
            "AcquireReturnsCommitReservation",
            "SameTickTensorAcquireConflict",
            "LmulAndMaskConflicts",
            "TldRvvReadAndWriteStall",
            "TstSourceStallsUntilVisDone",
            "TstNoImplicitV0Mask",
            "RegGroupState::PendingTensorDst",
            "RegGroupState::TensorSrcCaptured",
            "vm",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/state/reg_group_scoreboard.test.cc",
                    f"missing RegGroupScoreboard unit-test marker {marker}",
                )

    rvv_guard_hh = repo_root / "src" / "lpu" / "o3" / "RvvLpuIssueGuard.hh"
    if rvv_guard_hh.is_file():
        text = read_text(rvv_guard_hh)
        for marker in (
            "struct RvvRegGroupConflictSummary",
            "class RvvLpuIssueGuard",
            "canIssue",
            "buildAccessSpec",
            "RegGroupScoreboard",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/o3/RvvLpuIssueGuard.hh",
                    f"missing RVV issue guard interface marker {marker}",
                )

    rvv_guard_cc = repo_root / "src" / "lpu" / "o3" / "RvvLpuIssueGuard.cc"
    if rvv_guard_cc.is_file():
        text = read_text(rvv_guard_cc)
        for marker in (
            "RvvLpuIssueGuard::canIssue",
            "RvvLpuIssueGuard::buildAccessSpec",
            "srcRegIdx",
            "destRegIdx",
            "VecRegClass",
            "checkRvvIssue",
            "RvvAccessKind::Read",
            "RvvAccessKind::Write",
            "vlmul",
            "vm",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/o3/RvvLpuIssueGuard.cc",
                    f"missing RVV issue guard behavior marker {marker}",
                )

    lpu_cc = repo_root / "src" / "lpu" / "LPUTile.cc"
    if lpu_cc.is_file():
        text = read_text(lpu_cc)
        for marker in (
            "std::make_unique<RegGroupScoreboard>",
            "regGroupScoreboard->drain()",
            "regGroupScoreboard->hasSerializableLiveState()",
            "regGroupScoreboard->serialize(cp)",
            "regGroupScoreboard->unserialize(cp)",
            "regGroupScoreboard->evaluate()",
            "regGroupScoreboard->commitTick()",
            "RvvLpuIssueGuard guard",
            "guard.canIssue",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/lpu/LPUTile.cc",
                    f"missing LPUTile RegGroupScoreboard hook {marker}",
                )

    inst_queue_cc = repo_root / "src" / "cpu" / "o3" / "inst_queue.cc"
    if inst_queue_cc.is_file():
        text = read_text(inst_queue_cc)
        for marker in (
            "canIssueRvv",
            "issuing_inst->isVector()",
            "!issuing_inst->isNonSpeculative()",
            "RVV issue/select stalls on RegGroupScoreboard",
        ):
            if marker not in text:
                add_failure(
                    failures,
                    "pr8-evidence",
                    "src/cpu/o3/inst_queue.cc",
                    f"missing O3 RVV issue hook marker {marker}",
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

        validate_xtm_docs(repo_root, failures)
        validate_pr1_xtm_bridge(repo_root, failures)
        validate_pr2_completion_table(repo_root, failures)
        validate_pr4_taddr_table(repo_root, failures)
        validate_pr5_smem_subsystem(repo_root, failures)
        validate_pr6_tmem_subsystem(repo_root, failures)
        validate_pr7_range_scoreboard(repo_root, failures)
        validate_pr7_tensor_scheduler(repo_root, failures)
        validate_pr8_reg_group_scoreboard(repo_root, failures)
        validate_pr14_rvv_audit(repo_root, failures)
        validate_no_non_pr0_claims(repo_root, failures)
    except OSError as exc:
        print(f"PR evidence: ERROR\nERROR {exc}")
        return 2

    if failures:
        print("PR evidence: FAIL")
        for code, path, line, detail in sorted(failures):
            location = path
            if line:
                location = f"{location}:{line}"
            print(f"FAIL {code} {location} {detail}")
        return 1

    print("PR evidence: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
