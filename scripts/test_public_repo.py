#!/usr/bin/env python3
"""Offline verification suite for lorentz-phonology-falsification.

Verifies without external network access, GPU hardware, or non-standard
libraries (Python 3.10+ stdlib + NumPy only):
  1. Apache-2.0 LICENSE byte-identity and required repository layout.
  2. Strict RFC 8259 JSON parsing across all JSON artifacts.
  3. Generic offline security scan across every text file (including dotfiles
     and LICENSE) and full Git history (`git log --all -p --format=fuller`),
     with in-memory unit self-tests verifying detection of user home paths,
     mount/temp host paths, private RFC-1918/loopback IPv4 addresses, PEM
     private-key headers, secret-token prefixes, hardware/job/attestation IDs,
     and unauthorized blind vault identifiers (zero private names embedded in
     source or bytecode).
  4. Row-aligned, cell-by-cell reconciliation of R1 empirical tables from
     `data/r1_evidence/` CSVs and JSON into `README.md`,
     `PAPER_UNIFIED_LINGUISTICS_MVP.md`, `TOP_PAGE_SUMMARY.md`, `index.html`,
     and `audio_demos/index.html`, with in-memory swapped-cell negative
     controls.
  5. All 9/9 WAV files (22.05 kHz 16-bit PCM mono, frame counts, exact
     durations, non-silent, non-clipping, SHA-256 parity with manifest).
  6. All 5/5 PNG files (4 figures + logo: CRC32, IEND, zero tEXt/iTXt/zTXt
     chunks, 300-DPI pHYs on Figs 3-4, SHA-256 parity).
  7. All relative links in Markdown files and both root `index.html` and
     `audio_demos/index.html` resolve on disk with zero 404s and zero external
     CDN links in offline HTML.
  8. All 95 bibliography entries (56/56 Codex + 53/53 Gemini mandatory refs),
     alphabetical order, body citation coverage, and `RELATED_RESEARCHERS.md`
     completeness.
  9. Pure-CPU FIT-only prototype isolation (0 held-out overlap, 192/192 cells),
     exact 64/64 FIT `ARM_3` centroid Rosetta-8 slice reconstruction (< 1e-12),
     and independent 800/800 OOD Rosetta-8 slice distance/rank/centroid
     alignment recomputation against `per_lexeme_ood_predictions.csv` (with
     zeroed-vector and row-reversal negative controls; full 39D re-assignment
     requires external 31D Lorentz WOLD inputs not bundled here).
 10. Direct on-disk Demo 4B F0 verification via pure-NumPy autocorrelation and
     YIN.
 11. Top-Page Summary <= 400-word cap (all counters) and house-style checks.
 12. `SHA256SUMS.txt` integrity (when present).
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import re
import struct
import subprocess
import unicodedata
import unittest
import wave
import zlib
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = REPO_ROOT / "audio_demos"
FIG_DIR = REPO_ROOT / "figures"
DATA_DIR = REPO_ROOT / "data" / "r1_evidence"
AUDITS_DIR = REPO_ROOT / "audits"

APACHE_2_0_SHA256 = (
    "d8828ca49a3521849730f67aba7d5db3597fa46be204c1f5f3b3d6ae8e3140ac"
)
OOD_RO8_LEXEME_BINDING_SHA256 = (
    "fd055669483d48c0dcc4f1632f1b04d6bee7c9b681a5664e4c9f7682167c074c"
)

# Pure generic security regex patterns ONLY (zero private identifiers).
GENERIC_SECURITY_PATTERNS: list[tuple[str, str, int]] = [
    (
        "unix_macos_home_path",
        r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9_.-]+(?:/|\b)",
        re.I,
    ),
    ("windows_user_path", r"[A-Za-z]:\\Users\\", re.I),
    ("mount_host_path", r"(?<![A-Za-z0-9_])/mnt/[A-Za-z0-9_.-]+", re.I),
    ("tmp_host_path", r"(?<![A-Za-z0-9_])/tmp/[A-Za-z0-9_.-]+", re.I),
    (
        "private_or_loopback_ipv4",
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|127\.\d{1,3}\.\d{1,3}\.\d{1,3})\b",
        0,
    ),
    ("pem_private_key", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", 0),
    (
        "secret_token_prefix",
        r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"
        r"|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b",
        0,
    ),
    ("gpu_uuid", r"\bGPU-[0-9a-fA-F]{6,}\b", 0),
    ("job_id", r"\bjob-\d{6,}-[0-9a-fA-F]+\b", re.I),
    ("attestation_id", r"\batt-[0-9a-fA-F]{6,}\b", re.I),
    ("gpu_timestamp_job_id", r"\bgpu-\d{8}T\d{6}Z-[0-9a-fA-F]+\b", re.I),
]

ALLOWED_VAULT_IDS = frozenset(
    {
        "blind_qmd_rosetta_tokenizer_toy_20261215",
        "sibling-blind",
        "double-blind",
        "single-blind",
        "gemini-sibling-blind-audit-b",
    }
)

VAULT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:blind[-_][a-z0-9_-]+"
    r"|[a-z0-9_-]+[-_]blind(?:[-_][a-z0-9_-]+)?)(?![A-Za-z0-9_-])",
    re.I,
)

BANNED_STYLE_PATTERNS = [
    r"and here'?s the kicker",
    r"sounds obvious,\s*right",
    r"rock-solid",
    r"\btrivially\b",
    r"game-changing",
    r"here'?s why that matters",
    r"the good part\s*[—–-]",
    r"this isn'?t a\b.*—\s*it'?s a\b",
    r"double-confirmed",
    r"pre-registered recorded-speech",
    r"pre-registered speech benchmark",
]

BINARY_SUFFIXES = {
    ".wav",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".zip",
    ".gz",
}


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file.

    Args:
        path: Filesystem path to the file to hash.

    Returns:
        64-character lowercase SHA-256 hex digest string.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_dec(val: str | float | Decimal, places: int = 4) -> str:
    """Format a numeric value using half-up decimal rounding.

    Args:
        val: Numeric value or numeric string to format.
        places: Number of decimal places to retain.

    Returns:
        Fixed-point decimal string rounded with ``ROUND_HALF_UP``.
    """
    q = (
        Decimal("1")
        if places == 0
        else Decimal("0." + "0" * (places - 1) + "1")
    )
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def load_external_denylist_terms() -> list[str]:
    """Load optional operator-supplied denylist terms from disk.

    Reads the newline-delimited file referenced by the
    ``EXTRA_PRIVATE_DENYLIST_FILE`` environment variable, ignoring blank
    lines and ``#`` comments.

    Returns:
        List of stripped denylist terms, or an empty list if unset.

    Raises:
        AssertionError: If ``EXTRA_PRIVATE_DENYLIST_FILE`` points to a
            missing file.
    """
    env_path = os.environ.get("EXTRA_PRIVATE_DENYLIST_FILE", "").strip()
    if not env_path:
        return []
    p = Path(env_path)
    if not p.is_file():
        raise AssertionError(
            f"EXTRA_PRIVATE_DENYLIST_FILE does not exist: {env_path}"
        )
    terms: list[str] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            terms.append(s)
    return terms


def _iter_code_string_constants(code_obj) -> list[str]:
    """Extract string and byte constants recursively from a code object.

    Args:
        code_obj: Compiled Python ``types.CodeType`` object.

    Returns:
        All ``str`` constants and Latin-1 decoded ``bytes`` constants found
        across nested code objects, tuples, and frozensets.
    """
    found: list[str] = []
    stack = [code_obj]
    while stack:
        cur = stack.pop()
        for c in cur.co_consts:
            if isinstance(c, str):
                found.append(c)
            elif isinstance(c, bytes):
                found.append(c.decode("latin1"))
            elif hasattr(c, "co_consts"):
                stack.append(c)
            elif isinstance(c, (tuple, frozenset)):
                for sub in c:
                    if isinstance(sub, str):
                        found.append(sub)
                    elif isinstance(sub, bytes):
                        found.append(sub.decode("latin1"))
                    elif hasattr(sub, "co_consts"):
                        stack.append(sub)
    return found


def scan_python_bytecode_consts(
    source_text: str,
    source_label: str,
    extra_terms: list[str] | None = None,
) -> list[str]:
    """Compile Python source in memory and scan recursive ``co_consts``.

    Compiling detects compile-time literal folding that could evade plain
    text regex scans.

    Args:
        source_text: Python source code to compile.
        source_label: Human-readable label included in match reports.
        extra_terms: Optional additional denylist terms to scan for.

    Returns:
        List of formatted security leak hit descriptions.
    """
    code_obj = compile(source_text, source_label, "exec")
    hits: list[str] = []
    for const_s in _iter_code_string_constants(code_obj):
        hits.extend(
            scan_text_for_security_leaks(
                const_s,
                f"{source_label}:co_consts",
                extra_terms=extra_terms,
            )
        )
    return hits


def scan_text_for_security_leaks(
    text: str,
    source_label: str,
    extra_terms: list[str] | None = None,
) -> list[str]:
    """Scan text for generic secret, path, network, or vault leaks.

    Args:
        text: Input string to scan.
        source_label: Label identifying the text source in reports.
        extra_terms: Optional operator-supplied denylist terms.

    Returns:
        List of formatted violation messages; empty when clean.
    """
    hits: list[str] = []
    for rule_name, pat, flags in GENERIC_SECURITY_PATTERNS:
        m = re.search(pat, text, flags)
        if m is not None:
            hits.append(
                f"[{rule_name}] matched {m.group(0)!r} in {source_label}"
            )
    for m in VAULT_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok.lower() not in ALLOWED_VAULT_IDS:
            hits.append(
                f"[unauthorized_vault_token] matched {tok!r} in "
                f"{source_label}"
            )
    if extra_terms:
        for term in extra_terms:
            pattern = (
                r"(?<![A-Za-z0-9_])"
                + re.escape(term)
                + r"(?![A-Za-z0-9_])"
            )
            if re.search(pattern, text, re.I):
                hits.append(
                    f"[external_denylist_term] matched {term!r} in "
                    f"{source_label}"
                )
    return hits


def parse_markdown_tables(md_text: str) -> list[list[list[str]]]:
    """Extract Markdown pipe tables as lists of rows.

    Header separator rows (e.g. ``|---|---:|``) are excluded.

    Args:
        md_text: Raw Markdown document text.

    Returns:
        List of tables, where each table is a list of cell-string rows.
    """
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            current.append(cells)
        else:
            if current:
                tables.append(current)
                current = []
    if current:
        tables.append(current)
    return tables


def _clean_cell(cell: str) -> str:
    """Strip Markdown bold and inline-code formatting from a table cell.

    Args:
        cell: Raw cell string from a Markdown table.

    Returns:
        Trimmed cell text with ``**`` and backticks removed.
    """
    return cell.replace("**", "").replace("`", "").strip()


def reconcile_six_arm_markdown_table(
    md_text: str,
    arm_rows: dict[str, dict[str, str]],
    doc_name: str,
) -> None:
    """Reconcile a 6-arm Markdown summary table against sealed CSV rows.

    Args:
        md_text: Markdown document text containing the six-arm table.
        arm_rows: Mapping from ``arm_id`` to CSV row dicts from
            ``arm_summary_table.csv``.
        doc_name: Document name for assertion error context.

    Raises:
        AssertionError: If the table is missing, malformed, missing arms,
            or has any cell value inconsistent with ``arm_rows``.
    """
    target_table: list[list[str]] | None = None
    for tbl in parse_markdown_tables(md_text):
        if len(tbl) < 7:
            continue
        first_col_joined = " ".join(row[0] for row in tbl[1:])
        if (
            "ARM_0_RANDOM8_LEN" in first_col_joined
            and "ARM_3C_QMD_PULLBACK_TOPO" in first_col_joined
        ):
            target_table = tbl
            break
    if target_table is None:
        raise AssertionError(
            f"Could not locate 6-arm summary table in {doc_name}"
        )

    headers = [_clean_cell(h) for h in target_table[0]]
    col_idx = {h: i for i, h in enumerate(headers)}

    def _find_col(prefix: str) -> int | None:
        """Return the column index whose header starts with ``prefix``.

        Args:
            prefix: Expected header prefix.

        Returns:
            Zero-based column index, or ``None`` if absent.
        """
        for h, idx in col_idx.items():
            if h.startswith(prefix):
                return idx
        return None

    idx_used = _find_col("Used Cells")
    idx_t1 = _find_col("Task 1 Sem Acc")
    idx_t1_cb = _find_col("Task 1 CB AUROC")
    idx_t1_cont = _find_col("Task 1 Cont AUROC")
    idx_t2 = _find_col("Task 2 Phon Acc")
    idx_t3 = _find_col("Task 3 Morph Acc")
    idx_t4 = _find_col("Task 4 Joint Acc")
    idx_utf8 = _find_col("UTF-8 Round-Trip")

    if None in (idx_used, idx_t1, idx_t2, idx_t3, idx_t4):
        raise AssertionError(
            f"Missing expected columns in {doc_name} 6-arm table: {headers}"
        )

    seen_arms: set[str] = set()
    for row in target_table[1:]:
        if len(row) != len(headers):
            raise AssertionError(
                f"Column count mismatch in {doc_name} row {row!r}"
            )
        arm_cell = _clean_cell(row[0])
        matched_arm = next(
            (aid for aid in arm_rows if arm_cell.startswith(aid)), None
        )
        if matched_arm is None:
            raise AssertionError(
                f"Unrecognized arm row {row[0]!r} in {doc_name}"
            )
        if matched_arm in seen_arms:
            raise AssertionError(
                f"Duplicate arm row {matched_arm!r} in {doc_name}"
            )
        seen_arms.add(matched_arm)
        r = arm_rows[matched_arm]

        # Used Cells (Entropy)
        used_txt = _clean_cell(row[idx_used])  # type: ignore[index]
        exp_used = (
            f"{int(r['used_cells_test'])} "
            f"({fmt_dec(r['entropy_bits_test'], 3)})"
        )
        if used_txt != exp_used:
            raise AssertionError(
                f"{doc_name} {matched_arm} Used Cells: "
                f"got {used_txt!r}, expected {exp_used!r}"
            )

        # Task 1 Sem Acc
        t1_txt = _clean_cell(row[idx_t1])  # type: ignore[index]
        exp_t1 = fmt_dec(r["task1_sem_acc"], 4)
        if t1_txt != exp_t1:
            raise AssertionError(
                f"{doc_name} {matched_arm} Task 1 Sem Acc: "
                f"got {t1_txt!r}, expected {exp_t1!r}"
            )

        if idx_t1_cb is not None:
            cb_txt = _clean_cell(row[idx_t1_cb])
            exp_cb = fmt_dec(r["task1_codebook_macro_auroc"], 4)
            if cb_txt != exp_cb:
                raise AssertionError(
                    f"{doc_name} {matched_arm} Task 1 CB AUROC: "
                    f"got {cb_txt!r}, expected {exp_cb!r}"
                )

        if idx_t1_cont is not None:
            cont_txt = _clean_cell(row[idx_t1_cont])
            exp_cont = fmt_dec(r["task1_cont_macro_auroc"], 4)
            if cont_txt != exp_cont:
                raise AssertionError(
                    f"{doc_name} {matched_arm} Task 1 Cont AUROC: "
                    f"got {cont_txt!r}, expected {exp_cont!r}"
                )

        # Task 2 Phon Acc (Cos)
        t2_txt = _clean_cell(row[idx_t2])  # type: ignore[index]
        exp_t2 = (
            f"{fmt_dec(r['task2_phon_acc'], 4)} "
            f"({fmt_dec(r['task2_phon_mean_cos'], 4)})"
        )
        if t2_txt != exp_t2:
            raise AssertionError(
                f"{doc_name} {matched_arm} Task 2 Phon: "
                f"got {t2_txt!r}, expected {exp_t2!r}"
            )

        # Task 3 Morph Acc (AUROC)
        t3_txt = _clean_cell(row[idx_t3])  # type: ignore[index]
        exp_t3 = (
            f"{fmt_dec(r['task3_morph_acc'], 4)} "
            f"({fmt_dec(r['task3_morph_auroc'], 4)})"
        )
        if t3_txt != exp_t3:
            raise AssertionError(
                f"{doc_name} {matched_arm} Task 3 Morph: "
                f"got {t3_txt!r}, expected {exp_t3!r}"
            )

        # Task 4 Joint Acc
        t4_txt = _clean_cell(row[idx_t4])  # type: ignore[index]
        exp_t4 = fmt_dec(r["task4_joint_acc"], 4)
        if t4_txt != exp_t4:
            raise AssertionError(
                f"{doc_name} {matched_arm} Task 4 Joint: "
                f"got {t4_txt!r}, expected {exp_t4!r}"
            )

        if idx_utf8 is not None:
            utf8_txt = _clean_cell(row[idx_utf8])
            exp_utf8 = (
                "100.0%"
                if r["utf8_roundtrip_100pct"] == "True"
                else r["utf8_roundtrip_100pct"]
            )
            if utf8_txt != exp_utf8:
                raise AssertionError(
                    f"{doc_name} {matched_arm} UTF-8: "
                    f"got {utf8_txt!r}, expected {exp_utf8!r}"
                )

    if seen_arms != set(arm_rows.keys()):
        raise AssertionError(
            f"{doc_name} missing arms: {set(arm_rows.keys()) - seen_arms}"
        )


def reconcile_readme_method_comparison_table(
    readme_text: str,
    arm_rows: dict[str, dict],
) -> None:
    """Reconcile internal arm rows in the README method-comparison table.

    Checks ``ARM_2``, ``ARM_3``, ``ARM_3C``, and ``ARM_1`` metrics against
    ``arm_summary_table.csv``.

    Args:
        readme_text: Full ``README.md`` text.
        arm_rows: Mapping from ``arm_id`` to CSV row dicts.

    Raises:
        AssertionError: If the comparison table is missing, omits internal
            arm rows, or reports inconsistent metrics.
    """
    tables = parse_markdown_tables(readme_text)
    comp_tbl = None
    for t in tables:
        if len(t) >= 5 and _clean_cell(t[0][0]) == "Method / Lineage":
            comp_tbl = t
            break
    if comp_tbl is None:
        raise AssertionError(
            "README.md missing Method / Lineage comparison table"
        )
    checks = {
        "ARM_2": (
            "ARM_2_CT08_LORENTZ",
            [
                ("Task 2 Phon", "task2_phon_acc"),
                ("Task 4 Joint", "task4_joint_acc"),
                ("Task 1 Sem", "task1_sem_acc"),
            ],
        ),
        "ARM_3": (
            "ARM_3_QMD_ROSETTA_TOPO",
            [
                ("Task 2 Phon", "task2_phon_acc"),
                ("Task 4 Joint", "task4_joint_acc"),
                ("Task 1 Sem", "task1_sem_acc"),
            ],
        ),
        "ARM_3C": (
            "ARM_3C_QMD_PULLBACK_TOPO",
            [
                ("Task 2 Phon", "task2_phon_acc"),
                ("Task 4 Joint", "task4_joint_acc"),
                ("Task 1 Sem", "task1_sem_acc"),
            ],
        ),
        "ARM_1": (
            "ARM_1_FLAT_BPE",
            [
                ("OOD PanPhon acc", "task2_phon_acc"),
                ("Task 4 joint", "task4_joint_acc"),
                ("Task 1 semantics", "task1_sem_acc"),
            ],
        ),
    }
    found: set[str] = set()
    for row in comp_tbl[1:]:
        label_clean = _clean_cell(row[0])
        metric_cell = _clean_cell(row[4])
        for tag, (arm_key, expected_pairs) in checks.items():
            if re.search(rf"\b{re.escape(tag)}\b", label_clean):
                found.add(tag)
                r = arm_rows[arm_key]
                for phrase, col in expected_pairs:
                    exp = fmt_dec(r[col], 4)
                    if phrase in (
                        "OOD PanPhon acc",
                        "Task 4 joint",
                        "Task 1 semantics",
                    ):
                        pat = rf"\b{re.escape(exp)}\s+{re.escape(phrase)}"
                    else:
                        pat = rf"{re.escape(phrase)}\s+{re.escape(exp)}\b"
                    if not re.search(pat, metric_cell):
                        raise AssertionError(
                            f"README comparison row {tag} failed "
                            f"{phrase}={exp!r}: cell={metric_cell!r}"
                        )
    if found != set(checks.keys()):
        missing = set(checks.keys()) - found
        raise AssertionError(
            f"README comparison table missing internal arm rows: {missing}"
        )


def reconcile_html_demo_tables(
    html_txt: str,
    html_name: str,
    lex_rows: dict[int, dict],
    manifest: dict,
) -> None:
    """Reconcile Demo 1, Demo 2, and Demo 3 HTML tables cell-by-cell.

    Verifies lexeme IDs, FIT cell IDs, member counts, PASS/FAIL badges,
    cosine similarities, formant pairs, and ordered Demo 3 neighbor chains.

    Args:
        html_txt: Raw HTML document text.
        html_name: HTML filename for assertion error messages.
        lex_rows: Mapping from ``lex_id`` to sealed OOD prediction dicts.
        manifest: Parsed ``audio_demos_manifest.json`` dictionary.

    Raises:
        AssertionError: If any HTML table row or cell deviates from the
            sealed manifest or per-lexeme CSV.
    """
    demos_by_id = {d["demo_id"]: d for d in manifest["demos"]}
    tr_blocks = re.findall(r"<tbody>(.*?)</tbody>", html_txt, re.S)
    if len(tr_blocks) < 3:
        raise AssertionError(
            f"Expected >= 3 HTML table bodies (Demos 1-3) in {html_name}, "
            f"got {len(tr_blocks)}"
        )

    demo_specs = (
        (
            0,
            "demo1",
            "arm1_code",
            "arm1_t2",
            "arm1_fit_cell_member_count",
            "cos_target_arm1_fit_cell",
            "vocal_tract_arm1_fit",
        ),
        (
            1,
            "demo2",
            "arm3_code",
            "arm3_t2",
            "arm3_fit_cell_member_count",
            "cos_target_arm3_fit_cell",
            "vocal_tract_arm3_fit",
        ),
    )
    for (
        tbl_idx,
        demo_key,
        other_arm_col,
        other_t2_col,
        other_count_key,
        other_key,
        other_vt_key,
    ) in demo_specs:
        rows_html = re.findall(r"<tr>(.*?)</tr>", tr_blocks[tbl_idx], re.S)
        manifest_items = demos_by_id[demo_key]["lexemes"]
        if len(rows_html) != len(manifest_items):
            raise AssertionError(f"{html_name} {demo_key} row count mismatch")
        for row_html, item in zip(rows_html, manifest_items):
            tds = [
                re.sub(r"<[^>]+>", "", html.unescape(td)).strip()
                for td in re.findall(r"<td>(.*?)</td>", row_html, re.S)
            ]
            lid = int(item["lex_id"])
            sr = lex_rows[lid]
            if tds[0] != str(lid):
                raise AssertionError(
                    f"{html_name} {demo_key} lex_id mismatch: "
                    f"{tds[0]} vs {lid}"
                )
            exp_a2_status = "PASS" if int(sr["arm2_t2"]) == 1 else "FAIL"
            exp_ot_status = "PASS" if int(sr[other_t2_col]) == 1 else "FAIL"
            exp_a2_n = int(item["arm2_fit_cell_member_count"])
            exp_ot_n = int(item[other_count_key])
            a2_tag = f"FIT Cell {sr['arm2_code']} (n={exp_a2_n})"
            if a2_tag not in tds[3]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} ARM_2 cell/count mismatch: "
                    f"{tds[3]!r}"
                )
            opp_a2 = "FAIL" if exp_a2_status == "PASS" else "PASS"
            if exp_a2_status not in tds[3] or opp_a2 in tds[3]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} ARM_2 status badge "
                    f"mismatch: {tds[3]!r}"
                )
            a2_cos = f"cos {item['cos_target_arm2_fit_cell']:.4f}"
            if a2_cos not in tds[3]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} ARM_2 cos mismatch: "
                    f"{tds[3]!r}"
                )
            ot_tag = f"FIT Cell {sr[other_arm_col]} (n={exp_ot_n})"
            if ot_tag not in tds[4]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} other cell/count mismatch: "
                    f"{tds[4]!r}"
                )
            opp_ot = "FAIL" if exp_ot_status == "PASS" else "PASS"
            if exp_ot_status not in tds[4] or opp_ot in tds[4]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} other status badge "
                    f"mismatch: {tds[4]!r}"
                )
            ot_cos = f"cos {item[other_key]:.4f}"
            if ot_cos not in tds[4]:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} other cos mismatch: "
                    f"{tds[4]!r}"
                )
            vt_t = item["vocal_tract_target"]
            vt_a2 = item["vocal_tract_arm2_fit"]
            vt_ot = item[other_vt_key]
            exp_fmt = (
                f"{round(vt_t['f1_hz'])}/{round(vt_t['f2_hz'])} → "
                f"{round(vt_a2['f1_hz'])}/{round(vt_a2['f2_hz'])} vs "
                f"{round(vt_ot['f1_hz'])}/{round(vt_ot['f2_hz'])} Hz"
            )
            if tds[5] != exp_fmt:
                raise AssertionError(
                    f"{html_name} {demo_key} {lid} formants mismatch: "
                    f"got {tds[5]!r}, expected {exp_fmt!r}"
                )

    # Demo 3 table (Native 31D FP64 Lorentz vs 2D PCA Flattened)
    d3 = demos_by_id["demo3"]
    d3_rows = re.findall(r"<tr>(.*?)</tr>", tr_blocks[2], re.S)
    if len(d3_rows) != 2:
        raise AssertionError(
            f"{html_name} Demo 3 expected 2 rows, got {len(d3_rows)}"
        )
    expected_d3 = [
        (
            "Native 31D FP64 Lorentz",
            f"{d3['native_31d_mean_panphon_cos']:.4f}",
            d3["native_31d_chain"],
        ),
        (
            "2D PCA Flattened",
            f"{d3['pca_2d_mean_panphon_cos']:.4f}",
            d3["pca_2d_chain"],
        ),
    ]
    for row_html, (exp_label, exp_mean, exp_chain) in zip(
        d3_rows, expected_d3
    ):
        tds = [
            re.sub(r"<[^>]+>", "", html.unescape(td)).strip()
            for td in re.findall(r"<td>(.*?)</td>", row_html, re.S)
        ]
        if exp_label not in tds[0]:
            raise AssertionError(
                f"{html_name} Demo 3 label mismatch: "
                f"{tds[0]!r} missing {exp_label!r}"
            )
        if tds[1] != exp_mean:
            raise AssertionError(
                f"{html_name} Demo 3 mean cosine mismatch for {exp_label}: "
                f"got {tds[1]!r}, expected {exp_mean!r}"
            )
        observed_ids = re.findall(r"\b\d{6}\b", tds[2])
        expected_ids = [str(step["lex_id"]) for step in exp_chain]
        if observed_ids != expected_ids:
            raise AssertionError(
                f"{html_name} Demo 3 ordered neighbor chain mismatch for "
                f"{exp_label}: got {observed_ids}, expected {expected_ids}"
            )


def verify_arm3_ood_rosetta8_slice(
    ood_lex_ids: list[int],
    ro8_ood: np.ndarray,
    mu_b: np.ndarray,
    sd_b: np.ndarray,
    centroids: np.ndarray,
    arm3_codes: np.ndarray,
) -> dict[str, float]:
    """Verify ID-keyed 800/800 OOD Rosetta-8 vectors against ARM_3 centroids.

    Binds every ordered ``(lex_id, arm3_code, 8D vector)`` row to
    ``OOD_RO8_LEXEME_BINDING_SHA256``, then recomputes the full ``800 x 64``
    squared Euclidean distance matrix on the FIT-standardized Rosetta-8
    slice (``centroids[:, 31:39]``) and checks non-degeneracy, distance
    separation, rank concentration, and per-cell OOD centroid correlation.

    Args:
        ood_lex_ids: Ordered list of 800 unique held-out lexeme IDs.
        ro8_ood: Array of shape ``(800, 8)`` containing OOD Rosetta-8 values.
        mu_b: FIT mean vector of shape ``(8,)``.
        sd_b: FIT standard-deviation vector of shape ``(8,)``.
        centroids: Array of shape ``(64, 39)`` of ``ARM_3`` k-means centroids.
        arm3_codes: Integer array of shape ``(800,)`` of sealed ``arm3_code``
            assignments.

    Returns:
        Dictionary of recomputed summary diagnostics (``mean_d2_assigned``,
        ``d2_ratio``, ``median_rank``, ``mean_rank``, ``frac_top10``,
        ``frac_top1``, ``cell_corr``).

    Raises:
        AssertionError: If shapes, finiteness, row binding digest, or any
            distance/rank/correlation threshold fails.
    """
    if len(ood_lex_ids) != 800 or len(set(ood_lex_ids)) != 800:
        raise AssertionError("ood_lex_ids must contain 800 unique lexeme IDs")
    if ro8_ood.shape != (800, 8) or not np.all(np.isfinite(ro8_ood)):
        raise AssertionError("ro8_ood must be finite with shape (800, 8)")
    if len(np.unique(ro8_ood, axis=0)) != 800:
        raise AssertionError(
            "ro8_ood does not contain 800 distinct held-out rows"
        )
    h = hashlib.sha256()
    for lid, c3, vec in zip(
        ood_lex_ids, arm3_codes.tolist(), ro8_ood.tolist()
    ):
        row_s = (
            f"{int(lid)}:{int(c3)}:"
            + ",".join(repr(float(v)) for v in vec)
            + "\n"
        )
        h.update(row_s.encode("ascii"))
    row_binding_digest = h.hexdigest()
    if row_binding_digest != OOD_RO8_LEXEME_BINDING_SHA256:
        raise AssertionError(
            f"Per-lexeme OOD Rosetta-8 binding mismatch: got "
            f"{row_binding_digest}, expected {OOD_RO8_LEXEME_BINDING_SHA256}"
        )
    col_stds = ro8_ood.std(axis=0)
    if float(np.min(col_stds)) <= 0.01:
        raise AssertionError(
            f"Degenerate ro8_ood column std: min={float(np.min(col_stds))}"
        )

    z_ro8_ood = ((ro8_ood - mu_b[None, :]) / sd_b[None, :]) / math.sqrt(8.0)
    c_ro8 = centroids[:, 31:39]  # (64, 8)
    d2_all = np.sum(
        (z_ro8_ood[:, None, :] - c_ro8[None, :, :]) ** 2, axis=2
    )  # (800, 64)
    d2_assigned = d2_all[np.arange(800), arm3_codes]
    ranks = np.sum(d2_all < d2_assigned[:, None], axis=1) + 1

    mean_d2_assigned = float(np.mean(d2_assigned))
    mean_d2_all = float(np.mean(d2_all))
    d2_ratio = mean_d2_assigned / mean_d2_all
    median_rank = float(np.median(ranks))
    mean_rank = float(np.mean(ranks))
    frac_top10 = float(np.mean(ranks <= 10))
    frac_top1 = float(np.mean(ranks == 1))

    ood_cell_means: list[np.ndarray] = []
    cent_cell_means: list[np.ndarray] = []
    for c in range(64):
        mask = arm3_codes == c
        if int(np.sum(mask)) > 0:
            ood_cell_means.append(z_ro8_ood[mask].mean(axis=0))
            cent_cell_means.append(c_ro8[c])
    if len(ood_cell_means) != 55:
        raise AssertionError(
            f"Expected 55 used OOD ARM_3 cells, got {len(ood_cell_means)}"
        )
    ood_arr = np.asarray(ood_cell_means, dtype=np.float64)
    cent_arr = np.asarray(cent_cell_means, dtype=np.float64)
    if float(np.std(ood_arr)) < 0.05:
        raise AssertionError("Collapsed OOD per-cell Rosetta-8 means")
    cell_corr = float(np.corrcoef(ood_arr.ravel(), cent_arr.ravel())[0, 1])

    if not (mean_d2_assigned < 0.65):
        raise AssertionError(
            f"OOD assigned 8D squared distance too large: "
            f"{mean_d2_assigned:.4f}"
        )
    if not (d2_ratio < 0.35):
        raise AssertionError(
            f"OOD assigned/all 8D distance ratio too large: {d2_ratio:.4f}"
        )
    if not (median_rank <= 3.0 and mean_rank < 5.0):
        raise AssertionError(
            f"OOD assigned centroid rank degraded: "
            f"median={median_rank}, mean={mean_rank:.3f}"
        )
    if not (frac_top10 >= 0.90 and frac_top1 >= 0.30):
        raise AssertionError(
            f"OOD top-k rank concentration failed: "
            f"top10={frac_top10:.4f}, top1={frac_top1:.4f}"
        )
    if not (math.isfinite(cell_corr) and cell_corr >= 0.78):
        raise AssertionError(
            f"OOD per-cell Rosetta-8 mean correlation too low: "
            f"r={cell_corr:.4f}"
        )

    return {
        "mean_d2_assigned": mean_d2_assigned,
        "d2_ratio": d2_ratio,
        "median_rank": median_rank,
        "mean_rank": mean_rank,
        "frac_top10": frac_top10,
        "frac_top1": frac_top1,
        "cell_corr": cell_corr,
    }


def parse_strict_json(path: Path) -> dict:
    """Parse a JSON file under strict RFC 8259 rules.

    Rejects duplicate object keys and non-finite numeric constants
    (``NaN``, ``Infinity``, ``-Infinity``).

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed top-level JSON dictionary.

    Raises:
        ValueError: On duplicate keys, non-finite constants, or invalid JSON.
    """
    def _no_dups(pairs: list[tuple[str, object]]) -> dict:
        """Build a dict from key-value pairs while rejecting duplicates.

        Args:
            pairs: Sequence of ``(key, value)`` pairs from ``json.loads``.

        Returns:
            Dictionary constructed from ``pairs``.

        Raises:
            ValueError: If any key appears more than once.
        """
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            out[k] = v
        return out

    def _no_nonfinite(tok: str) -> None:
        """Reject non-finite JSON numeric tokens.

        Args:
            tok: Token encountered by ``json.loads``.

        Raises:
            ValueError: Always raised for non-finite tokens.
        """
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path.name}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_no_dups,
        parse_constant=_no_nonfinite,
    )


def read_wav_pcm16_mono(
    path: Path,
) -> tuple[np.ndarray, int, int, int, int]:
    """Read a 16-bit PCM WAV file and normalize samples to ``[-1, 1)``.

    Args:
        path: Path to the WAV file.

    Returns:
        Tuple ``(samples, sample_rate, channels, bits_per_sample, nframes)``
        with ``samples`` as a ``float64`` NumPy array.

    Raises:
        ValueError: If the WAV sample width is not 2 bytes (16-bit PCM).
    """
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sampwidth != 2:
        raise ValueError(
            f"Expected 16-bit PCM WAV, got sampwidth={sampwidth} "
            f"in {path.name}"
        )
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, sr, channels, sampwidth * 8, nframes


def verify_png_chunks(
    path: Path,
) -> tuple[bool, list[str], tuple[int, int] | None]:
    """Verify PNG signature, chunk CRCs, IEND termination, and metadata.

    Rejects embedded textual chunks (``tEXt``, ``iTXt``, ``zTXt``) and
    extracts metric ``pHYs`` pixels-per-meter density when present.

    Args:
        path: Path to the PNG image file.

    Returns:
        Tuple ``(is_valid, errors, phys_ppm)`` where ``phys_ppm`` is
        ``(ppux, ppuy)`` in pixels per meter if a metric ``pHYs`` chunk is
        present, otherwise ``None``.
    """
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False, ["bad PNG signature"], None
    pos = 8
    errs: list[str] = []
    seen_iend = False
    phys_ppm: tuple[int, int] | None = None
    while pos < len(raw):
        if pos + 12 > len(raw):
            errs.append("truncated PNG chunk")
            break
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        crc_expected = struct.unpack(
            ">I", raw[pos + 8 + length : pos + 12 + length]
        )[0]
        crc_actual = zlib.crc32(ctype + data) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            errs.append(f"CRC mismatch in chunk {ctype!r}")
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            errs.append(f"forbidden PNG text chunk {ctype!r}")
        if ctype == b"pHYs" and length == 9:
            ppux, ppuy, unit = struct.unpack(">IIB", data)
            if unit == 1:
                phys_ppm = (ppux, ppuy)
        pos += 12 + length
        if ctype == b"IEND":
            seen_iend = True
            break
    if not seen_iend:
        errs.append("missing IEND chunk")
    if pos != len(raw):
        errs.append(f"trailing bytes after IEND: {len(raw) - pos}")
    return (len(errs) == 0), errs, phys_ppm


def estimate_f0_autocorr(
    wav: np.ndarray,
    sr: int = 22050,
    frame_length: int = 1024,
    hop_length: int = 256,
    lag_min: int = 55,
    lag_max: int = 301,
) -> np.ndarray:
    """Estimate frame-level F0 via normalized autocorrelation.

    Args:
        wav: Mono waveform samples.
        sr: Sample rate in Hz.
        frame_length: Analysis window length in samples.
        hop_length: Hop size between consecutive frames in samples.
        lag_min: Minimum autocorrelation lag in samples.
        lag_max: Maximum autocorrelation lag in samples.

    Returns:
        1D ``float64`` array of per-frame F0 estimates in Hz (``NaN`` for
        unvoiced or below-energy frames).
    """
    y = np.asarray(wav, dtype=np.float64)
    n = len(y)
    if n < frame_length:
        return np.array([np.nan], dtype=np.float64)
    n_frames = 1 + (n - frame_length) // hop_length
    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    e_floor = 1e-4 * float(np.mean(y * y) + 1e-12)
    lags = np.arange(lag_min, lag_max + 1)
    for fi in range(n_frames):
        fr = y[fi * hop_length : fi * hop_length + frame_length]
        fr = fr - np.mean(fr)
        if float(np.dot(fr, fr)) / frame_length < e_floor:
            continue
        corr = np.empty(len(lags), dtype=np.float64)
        for k, lag in enumerate(lags):
            a = fr[: frame_length - lag]
            b = fr[lag:]
            den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)) + 1e-18)
            corr[k] = float(np.dot(a, b)) / den
        cmax = float(np.max(corr))
        if cmax < 0.72:
            continue
        thr = max(0.72, 0.92 * cmax)
        idx = None
        for k in range(1, len(corr) - 1):
            if (
                corr[k] >= thr
                and corr[k] >= corr[k - 1]
                and corr[k] >= corr[k + 1]
            ):
                idx = k
                break
        if idx is None:
            idx = int(np.argmax(corr))
        f0[fi] = sr / float(lags[idx])
    return f0


def estimate_f0_yin(
    wav: np.ndarray,
    sr: int = 22050,
    frame_length: int = 1024,
    hop_length: int = 256,
    fmin: float = 75.0,
    fmax: float = 360.0,
    threshold: float = 0.18,
) -> np.ndarray:
    """Estimate frame-level F0 via pure-NumPy YIN (CMNDF) with voicing gate.

    Args:
        wav: Mono waveform samples.
        sr: Sample rate in Hz.
        frame_length: Analysis window length in samples.
        hop_length: Hop size between consecutive frames in samples.
        fmin: Minimum detectable F0 in Hz.
        fmax: Maximum detectable F0 in Hz.
        threshold: Cumulative mean normalized difference threshold.

    Returns:
        1D ``float64`` array of per-frame F0 estimates in Hz (``NaN`` for
        unvoiced frames).
    """
    y = np.asarray(wav, dtype=np.float64)
    n = len(y)
    if n < frame_length:
        return np.array([np.nan], dtype=np.float64)
    tau_min = max(2, int(math.floor(sr / fmax)))
    tau_max = min(frame_length // 2, int(math.ceil(sr / fmin)))
    n_frames = 1 + (n - frame_length) // hop_length
    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    energy_floor = 1e-4 * float(np.mean(y * y) + 1e-12)
    for fi in range(n_frames):
        frame = y[fi * hop_length : fi * hop_length + frame_length]
        frame = frame - np.mean(frame)
        if float(np.mean(frame * frame)) < energy_floor:
            continue
        w = frame_length // 2
        diff = np.empty(tau_max + 1, dtype=np.float64)
        diff[0] = 0.0
        for tau in range(1, tau_max + 1):
            a = frame[:w]
            b = frame[tau : tau + w]
            diff[tau] = float(np.dot(a - b, a - b))
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running = np.cumsum(diff[1:])
        taus = np.arange(1, tau_max + 1, dtype=np.float64)
        cmndf[1:] = np.where(
            running > 1e-12,
            diff[1:] * taus / np.maximum(running, 1e-12),
            1.0,
        )
        sub = cmndf[tau_min : tau_max + 1]
        below = np.where(sub < threshold)[0]
        if len(below) > 0:
            idx = int(below[0]) + tau_min
            while idx + 1 <= tau_max and cmndf[idx + 1] < cmndf[idx]:
                idx += 1
        else:
            idx = int(np.argmin(sub)) + tau_min
            if cmndf[idx] > 0.38:
                continue
        if 1 <= idx < tau_max:
            y0, y1, y2 = cmndf[idx - 1], cmndf[idx], cmndf[idx + 1]
            denom = 2.0 * (y0 - 2.0 * y1 + y2)
            delta = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            tau_est = idx + float(np.clip(delta, -0.5, 0.5))
        else:
            tau_est = float(idx)
        if tau_est > 0.0:
            val = sr / tau_est
            if fmin <= val <= fmax:
                f0[fi] = val
    return f0


class TestPublicRepositoryIntegrity(unittest.TestCase):
    """End-to-end offline integrity suite for the public repository.

    Attributes:
        readme_text: Contents of ``README.md``.
        paper_text: Contents of ``PAPER_UNIFIED_LINGUISTICS_MVP.md``.
        top_text: Contents of ``TOP_PAGE_SUMMARY.md``.
        ack_text: Contents of ``ACKNOWLEDGEMENTS.md``.
        rel_text: Contents of ``RELATED_RESEARCHERS.md``.
        root_html: Contents of root ``index.html``.
        audio_html: Contents of ``audio_demos/index.html``.
        manifest: Parsed ``audio_demos/audio_demos_manifest.json``.
        fit_protos: Parsed ``audio_demos/fit_only_cell_prototypes.json``.
        arm3_witness: Parsed
            ``audio_demos/arm3_blackwell_feature_witness.json``.
        r1_results: Parsed ``data/r1_evidence/qmd_rosetta_results.json``.
        r1_prereg: Parsed R1 pre-registration JSON from ``data/r1_evidence/``.
        audit_codex: Parsed ``audits/novelty_audit_codex.json``.
        audit_gemini: Parsed ``audits/novelty_audit_gemini.json``.
        arm_rows: Mapping of ``arm_id`` to ``arm_summary_table.csv`` rows.
        fam_rows: Mapping of ``family_id`` to ``family_ood_breakdown.csv``
            rows.
        depth_rows: Mapping of ``depth_key`` to
            ``depth_resonance_and_pullback.csv`` rows.
        proj_rows: Mapping of ``geometry`` to
            ``projection_2d_distortion_audit.csv`` rows.
        lex_rows: Mapping of ``lex_id`` to
            ``per_lexeme_ood_predictions.csv`` rows.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Load all repository Markdown, HTML, JSON, and CSV artifacts once."""
        cls.readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        cls.paper_text = (
            REPO_ROOT / "PAPER_UNIFIED_LINGUISTICS_MVP.md"
        ).read_text(encoding="utf-8")
        cls.top_text = (REPO_ROOT / "TOP_PAGE_SUMMARY.md").read_text(
            encoding="utf-8"
        )
        cls.ack_text = (REPO_ROOT / "ACKNOWLEDGEMENTS.md").read_text(
            encoding="utf-8"
        )
        cls.rel_text = (REPO_ROOT / "RELATED_RESEARCHERS.md").read_text(
            encoding="utf-8"
        )
        cls.root_html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
        cls.audio_html = (AUDIO_DIR / "index.html").read_text(encoding="utf-8")

        cls.manifest = parse_strict_json(
            AUDIO_DIR / "audio_demos_manifest.json"
        )
        cls.fit_protos = parse_strict_json(
            AUDIO_DIR / "fit_only_cell_prototypes.json"
        )
        cls.arm3_witness = parse_strict_json(
            AUDIO_DIR / "arm3_blackwell_feature_witness.json"
        )
        cls.r1_results = parse_strict_json(
            DATA_DIR / "qmd_rosetta_results.json"
        )
        cls.r1_prereg = parse_strict_json(
            DATA_DIR / "PREREGISTRATION_QMD_ROSETTA_TOKENIZER_01_R1.json"
        )
        cls.audit_codex = parse_strict_json(
            AUDITS_DIR / "novelty_audit_codex.json"
        )
        cls.audit_gemini = parse_strict_json(
            AUDITS_DIR / "novelty_audit_gemini.json"
        )

        with (DATA_DIR / "arm_summary_table.csv").open(
            "r", encoding="utf-8"
        ) as fh:
            cls.arm_rows = {r["arm_id"]: r for r in csv.DictReader(fh)}
        with (DATA_DIR / "family_ood_breakdown.csv").open(
            "r", encoding="utf-8"
        ) as fh:
            cls.fam_rows = {r["family_id"]: r for r in csv.DictReader(fh)}
        with (DATA_DIR / "depth_resonance_and_pullback.csv").open(
            "r", encoding="utf-8"
        ) as fh:
            cls.depth_rows = {r["depth_key"]: r for r in csv.DictReader(fh)}
        with (DATA_DIR / "projection_2d_distortion_audit.csv").open(
            "r", encoding="utf-8"
        ) as fh:
            cls.proj_rows = {r["geometry"]: r for r in csv.DictReader(fh)}
        with (DATA_DIR / "per_lexeme_ood_predictions.csv").open(
            "r", encoding="utf-8"
        ) as fh:
            cls.lex_rows = {int(r["lex_id"]): r for r in csv.DictReader(fh)}

    def test_01_apache_license_and_required_layout(self) -> None:
        """Verify byte-identical Apache-2.0 LICENSE and required repo files."""
        lic = REPO_ROOT / "LICENSE"
        self.assertTrue(lic.exists(), "Missing LICENSE")
        self.assertEqual(
            sha256_file(lic),
            APACHE_2_0_SHA256,
            "LICENSE is not byte-identical Apache-2.0",
        )
        lic_txt = lic.read_text(encoding="utf-8")
        self.assertIn("Apache License", lic_txt)
        self.assertIn("Version 2.0, January 2004", lic_txt)

        required_files = [
            "LICENSE",
            ".gitignore",
            "README.md",
            "ACKNOWLEDGEMENTS.md",
            "RELATED_RESEARCHERS.md",
            "PAPER_UNIFIED_LINGUISTICS_MVP.md",
            "TOP_PAGE_SUMMARY.md",
            "index.html",
            "audio_demos/index.html",
            "audio_demos/atlas-logo.png",
            "audio_demos/audio_demos_manifest.json",
            "audio_demos/fit_only_cell_prototypes.json",
            "audio_demos/arm3_blackwell_feature_witness.json",
            "figures/fig1_rosetta_arms_depth_resonance.png",
            "figures/fig2_lorentz24d_vs_2d_distortion_pullback.png",
            "figures/fig3_audio_demos_spectrograms_and_f0.png",
            "figures/fig4_prosody_continuous_vs_staircase_f0.png",
            "data/r1_evidence/arm_summary_table.csv",
            "data/r1_evidence/family_ood_breakdown.csv",
            "data/r1_evidence/depth_resonance_and_pullback.csv",
            "data/r1_evidence/projection_2d_distortion_audit.csv",
            "data/r1_evidence/per_lexeme_ood_predictions.csv",
            "data/r1_evidence/qmd_rosetta_results.json",
            (
                "data/r1_evidence/"
                "PREREGISTRATION_QMD_ROSETTA_TOKENIZER_01_R1.json"
            ),
            "audits/novelty_audit_codex.json",
            "audits/novelty_audit_gemini.json",
            "scripts/test_public_repo.py",
        ]
        for rel in required_files:
            self.assertTrue(
                (REPO_ROOT / rel).is_file(),
                f"Missing required repo file: {rel}",
            )

    def test_02_generic_security_scan_files_and_git_history(self) -> None:
        """Run self-tested security leak scans over disk, bytecode, and git."""
        # 1. Unit self-test: synthetic probes MUST be caught by the scanner.
        synthetic_probes = [
            (
                "unix_macos_home_path",
                "".join(["/", "home", "/", "exampleuser", "/work"]),
            ),
            (
                "unix_macos_home_path",
                "".join(["/", "home", "/", "exampleuser"]),
            ),
            (
                "unix_macos_home_path",
                "".join(["/", "Users", "/", "exampleuser", "/work"]),
            ),
            (
                "unix_macos_home_path",
                "".join(["/", "Users", "/", "exampleuser"]),
            ),
            (
                "windows_user_path",
                "".join(["C", ":", "\\", "Users", "\\", "exampleuser"]),
            ),
            (
                "mount_host_path",
                "".join(["/", "mnt", "/", "volume0/data"]),
            ),
            (
                "tmp_host_path",
                "".join(["/", "tmp", "/", "scratch.log"]),
            ),
            ("private_or_loopback_ipv4", "".join(["10", ".0.0.42"])),
            ("private_or_loopback_ipv4", "".join(["192", ".168.1.5"])),
            ("private_or_loopback_ipv4", "".join(["172", ".16.5.9"])),
            ("private_or_loopback_ipv4", "".join(["127", ".0.0.1"])),
            (
                "pem_private_key",
                "".join(["-----BEGIN ", "OPENSSH ", "PRIVATE KEY-----"]),
            ),
            ("secret_token_prefix", "".join(["ghp_", "a" * 24])),
            ("secret_token_prefix", "".join(["sk-", "b" * 24])),
            ("secret_token_prefix", "".join(["sk-proj-", "A1_b2-C3" * 4])),
            ("secret_token_prefix", "".join(["hf_", "c" * 24])),
            ("secret_token_prefix", "".join(["AKIA", "0" * 16])),
            ("gpu_uuid", "".join(["GPU-", "deadbeef"])),
            ("job_id", "".join(["job-", "123456", "-abcd"])),
            ("attestation_id", "".join(["att-", "deadbeef"])),
            (
                "gpu_timestamp_job_id",
                "".join(["gpu-", "20260101", "T000000Z-deadbeef"]),
            ),
            ("unauthorized_vault_token", "".join(["blind", "-vault01"])),
            ("unauthorized_vault_token", "".join(["blind", "_vault01"])),
            ("unauthorized_vault_token", "".join(["example", "_blind"])),
            ("unauthorized_vault_token", "".join(["example", "-blind"])),
        ]
        for expected_rule, sample in synthetic_probes:
            hits = scan_text_for_security_leaks(sample, "synthetic_probe")
            self.assertTrue(
                any(f"[{expected_rule}]" in h for h in hits),
                f"Security scanner missed synthetic {expected_rule} probe "
                f"(hits={hits})",
            )

        # Operator-supplied external denylist hook self-test (synthetic term)
        ext_hits = scan_text_for_security_leaks(
            "deployed on synth-workstation-99 by synth-agent",
            "synthetic_ext",
            extra_terms=["synth-workstation-99", "synth-agent"],
        )
        self.assertEqual(
            len(ext_hits),
            2,
            f"Expected 2 external-denylist hits, got {ext_hits}",
        )

        # Allowed public study/methodology tokens must pass cleanly
        allowed_sample = (
            "blind_qmd_rosetta_tokenizer_toy_20261215 sibling-blind "
            "double-blind gemini-sibling-blind-audit-b"
        )
        self.assertEqual(
            scan_text_for_security_leaks(allowed_sample, "synthetic_allow"),
            [],
        )

        # Compiled-bytecode co_consts literal-folding negative control (MOD-6)
        folded_src = 'VAL = "synth-" + "workstation-" + "99"\n'
        folded_hits = scan_python_bytecode_consts(
            folded_src,
            "synthetic_folded.py",
            extra_terms=["synth-workstation-99"],
        )
        self.assertGreaterEqual(
            len(folded_hits),
            1,
            f"Bytecode co_consts scanner missed literal-folded term: "
            f"{folded_hits}",
        )

        extra_terms = load_external_denylist_terms()

        # 2. Scan ALL non-binary text files on disk and Python co_consts.
        checked = 0
        py_checked = 0
        all_hits: list[str] = []
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts or not p.is_file():
                continue
            if p.suffix.lower() in BINARY_SUFFIXES:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw:
                continue
            txt = raw.decode("utf-8")
            checked += 1
            rel = str(p.relative_to(REPO_ROOT))
            all_hits.extend(
                scan_text_for_security_leaks(
                    txt, rel, extra_terms=extra_terms
                )
            )
            if p.suffix == ".py":
                py_checked += 1
                all_hits.extend(
                    scan_python_bytecode_consts(
                        txt, rel, extra_terms=extra_terms
                    )
                )
        self.assertGreaterEqual(
            checked, 22, f"Expected >= 22 text files scanned, got {checked}"
        )
        self.assertGreaterEqual(
            py_checked, 1, "Expected >= 1 Python file compiled-const scanned"
        )
        self.assertEqual(
            all_hits, [], f"Security leak hits on disk/bytecode: {all_hits}"
        )

        # 3. Scan complete Git history when .git exists.
        if (REPO_ROOT / ".git").exists():
            proc = subprocess.run(
                ["git", "log", "--all", "-p", "--format=fuller"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertGreater(len(proc.stdout), 0, "Empty git log output")
            git_hits = scan_text_for_security_leaks(
                proc.stdout, "git-history", extra_terms=extra_terms
            )
            self.assertEqual(
                git_hits, [], f"Security leak hits in Git history: {git_hits}"
            )

    def test_03_reconcile_r1_csvs_and_public_tables(self) -> None:
        """Reconcile all sealed CSV metrics across Markdown and HTML docs."""
        self.assertEqual(len(self.lex_rows), 800)
        self.assertEqual(len(self.arm_rows), 6)
        self.assertEqual(len(self.fam_rows), 10)
        self.assertEqual(len(self.depth_rows), 5)
        self.assertEqual(len(self.proj_rows), 5)
        self.assertEqual(
            self.r1_results["overall_verdict"], "FALSIFIED_OR_KILLED"
        )
        self.assertIs(self.r1_results["certifies_zero_unknowns"], False)

        # 1. Recompute arm0..arm3 metrics from 800 per-lexeme OOD rows.
        for arm_id, prefix in (
            ("ARM_0_RANDOM8_LEN", "arm0"),
            ("ARM_1_FLAT_BPE", "arm1"),
            ("ARM_2_CT08_LORENTZ", "arm2"),
            ("ARM_3_QMD_ROSETTA_TOPO", "arm3"),
        ):
            r = self.arm_rows[arm_id]
            codes = [
                int(x[f"{prefix}_code"]) for x in self.lex_rows.values()
            ]
            self.assertEqual(len(set(codes)), int(r["used_cells_test"]))
            cnt = Counter(codes)
            ent = -sum(
                (c / 800.0) * math.log2(c / 800.0) for c in cnt.values()
            )
            self.assertAlmostEqual(
                ent, float(r["entropy_bits_test"]), places=5
            )
            for tcol, sc in (
                ("t1", "task1_sem_acc"),
                ("t2", "task2_phon_acc"),
                ("t3", "task3_morph_acc"),
                ("t4", "task4_joint_acc"),
            ):
                mean_acc = (
                    sum(
                        int(x[f"{prefix}_{tcol}"])
                        for x in self.lex_rows.values()
                    )
                    / 800.0
                )
                self.assertAlmostEqual(mean_acc, float(r[sc]), places=6)

        # 2. Recompute all 10 unseen families from per_lexeme_ood_predictions.
        by_fam: dict[str, list[dict]] = {}
        for x in self.lex_rows.values():
            by_fam.setdefault(x["family_id"], []).append(x)
        self.assertEqual(set(by_fam.keys()), set(self.fam_rows.keys()))
        for fid, rows in by_fam.items():
            self.assertEqual(len(rows), 80)
            fr = self.fam_rows[fid]
            for arm_id, pref in (
                ("ARM_0_RANDOM8_LEN", "arm0"),
                ("ARM_1_FLAT_BPE", "arm1"),
                ("ARM_2_CT08_LORENTZ", "arm2"),
                ("ARM_3_QMD_ROSETTA_TOPO", "arm3"),
            ):
                for tcol, sfx in (
                    ("t1", "t1_sem"),
                    ("t2", "t2_phon"),
                    ("t4", "t4_joint"),
                ):
                    acc = sum(int(x[f"{pref}_{tcol}"]) for x in rows) / 80.0
                    self.assertAlmostEqual(
                        acc, float(fr[f"{arm_id}_{sfx}"]), places=6
                    )

        # 3. Row-aligned 6-arm and README comparison table reconciliation.
        reconcile_six_arm_markdown_table(
            self.readme_text, self.arm_rows, "README.md"
        )
        reconcile_six_arm_markdown_table(
            self.paper_text, self.arm_rows, "PAPER_UNIFIED_LINGUISTICS_MVP.md"
        )
        reconcile_readme_method_comparison_table(
            self.readme_text, self.arm_rows
        )

        # Negative controls: swapped cells MUST fail reconciliation.
        swapped_readme = self.readme_text
        a1_line = next(
            ln
            for ln in swapped_readme.splitlines()
            if "| `ARM_1_FLAT_BPE`" in ln
        )
        a2_line = next(
            ln
            for ln in swapped_readme.splitlines()
            if "| `ARM_2_CT08_LORENTZ`" in ln
        )
        swapped_readme = swapped_readme.replace(
            a1_line, a1_line.replace("`0.4475`", "`0.7588`"), 1
        )
        swapped_readme = swapped_readme.replace(
            a2_line, a2_line.replace("`0.7588`", "`0.4475`"), 1
        )
        with self.assertRaises(AssertionError):
            reconcile_six_arm_markdown_table(
                swapped_readme, self.arm_rows, "README.md(swapped)"
            )

        swapped_comp = self.readme_text
        c2_line = next(
            ln
            for ln in swapped_comp.splitlines()
            if "| **Ours: `ARM_2`" in ln
        )
        c3_line = next(
            ln
            for ln in swapped_comp.splitlines()
            if "| **Ours: `ARM_3`" in ln
        )
        swapped_comp = swapped_comp.replace(
            c2_line, c2_line.replace("`0.7588`", "`0.5775`"), 1
        )
        swapped_comp = swapped_comp.replace(
            c3_line, c3_line.replace("`0.5775`", "`0.7588`"), 1
        )
        with self.assertRaises(AssertionError):
            reconcile_readme_method_comparison_table(
                swapped_comp, self.arm_rows
            )

        swapped_paper = self.paper_text
        p1_line = next(
            ln
            for ln in swapped_paper.splitlines()
            if "| `ARM_1_FLAT_BPE`" in ln
        )
        p2_line = next(
            ln
            for ln in swapped_paper.splitlines()
            if "| `ARM_2_CT08_LORENTZ`" in ln
        )
        swapped_paper = swapped_paper.replace(
            p1_line, p1_line.replace("`0.4475`", "`0.7588`"), 1
        )
        swapped_paper = swapped_paper.replace(
            p2_line, p2_line.replace("`0.7588`", "`0.4475`"), 1
        )
        with self.assertRaises(AssertionError):
            reconcile_six_arm_markdown_table(
                swapped_paper, self.arm_rows, "PAPER(swapped)"
            )

        # 4. Row-aligned reconciliation of PAPER Tables 3, 5, and 7.
        paper_tables = parse_markdown_tables(self.paper_text)

        # Table 3: 10 Glottolog families
        fam_tbl = next(
            t for t in paper_tables if _clean_cell(t[0][0]) == "Family (ID)"
        )
        self.assertEqual(len(fam_tbl), 11)
        seen_fams: set[str] = set()
        for row in fam_tbl[1:]:
            m = re.search(r"\(`([a-z0-9]+)`\)", row[0])
            self.assertIsNotNone(m, f"Missing family ID in Table 3 {row[0]!r}")
            assert m is not None
            fid = m.group(1)
            seen_fams.add(fid)
            fr = self.fam_rows[fid]
            self.assertEqual(_clean_cell(row[1]), fr["scripts"])
            expected_cols = [
                "ARM_1_FLAT_BPE_t2_phon",
                "ARM_2_CT08_LORENTZ_t2_phon",
                "ARM_3_QMD_ROSETTA_TOPO_t2_phon",
                "ARM_3C_QMD_PULLBACK_TOPO_t2_phon",
                "ARM_0_RANDOM8_LEN_t4_joint",
                "ARM_1_FLAT_BPE_t4_joint",
                "ARM_2_CT08_LORENTZ_t4_joint",
                "ARM_3_QMD_ROSETTA_TOPO_t4_joint",
                "ARM_3C_QMD_PULLBACK_TOPO_t4_joint",
            ]
            for c_i, col in enumerate(expected_cols, start=2):
                self.assertEqual(
                    _clean_cell(row[c_i]),
                    fmt_dec(fr[col], 4),
                    f"Table 3 {fid} {col}",
                )
        self.assertEqual(seen_fams, set(self.fam_rows.keys()))

        # Table 5: 5 frozen-LLM depths
        depth_tbl = next(
            t for t in paper_tables if _clean_cell(t[0][0]) == "Depth"
        )
        self.assertEqual(len(depth_tbl), 6)
        seen_depths: set[str] = set()
        for row in depth_tbl[1:]:
            dkey = _clean_cell(row[0])
            seen_depths.add(dkey)
            dr = self.depth_rows[dkey]
            self.assertEqual(_clean_cell(row[1]), dr["dim"])
            self.assertEqual(
                _clean_cell(row[2]), fmt_dec(dr["sem_k1_macro_auroc"], 4)
            )
            self.assertEqual(
                _clean_cell(row[3]), fmt_dec(dr["sem_k8_macro_auroc"], 4)
            )
            self.assertEqual(
                _clean_cell(row[4]), fmt_dec(dr["sem_k32_macro_auroc"], 4)
            )
            exp_rand = (
                f"{fmt_dec(dr['random8_median_auroc'], 4)} "
                f"({fmt_dec(dr['random8_max_auroc'], 4)})"
            )
            self.assertEqual(_clean_cell(row[5]), exp_rand)
            self.assertEqual(
                _clean_cell(row[6]), f"+{fmt_dec(dr['k8_minus_random8'], 4)}"
            )
            self.assertTrue(
                _clean_cell(row[7]).startswith(
                    fmt_dec(dr["phon_k8_macro_auroc"], 4)
                )
            )
        self.assertEqual(seen_depths, set(self.depth_rows.keys()))

        # Table 7: 5 projection geometries
        proj_tbl = next(
            t for t in paper_tables if _clean_cell(t[0][0]) == "Geometry"
        )
        self.assertEqual(len(proj_tbl), 6)
        seen_geoms: set[str] = set()
        for row in proj_tbl[1:]:
            geom = _clean_cell(row[0])
            seen_geoms.add(geom)
            pr = self.proj_rows[geom]
            self.assertEqual(_clean_cell(row[1]), pr["dim"])
            self.assertEqual(
                _clean_cell(row[2]), fmt_dec(pr["recall_at_10"], 4)
            )
            self.assertEqual(
                _clean_cell(row[3]), fmt_dec(pr["recall10_loss"], 4)
            )
            self.assertEqual(
                _clean_cell(row[4]), fmt_dec(pr["recall_at_20"], 4)
            )
            self.assertEqual(
                _clean_cell(row[5]), fmt_dec(pr["geodesic_spearman_r"], 4)
            )
            self.assertEqual(
                _clean_cell(row[6]),
                fmt_dec(pr["gromov_2delta_over_diam"], 4),
            )
            self.assertEqual(_clean_cell(row[8]), pr["betti0_l1_distortion"])
            self.assertEqual(
                _clean_cell(row[9]), pr["used_for_tokenizer_math"].lower()
            )
        self.assertEqual(seen_geoms, set(self.proj_rows.keys()))

        # 5. Headline numbers & disclosures across Markdown and HTML pages.
        for expected in (
            "FALSIFIED_OR_KILLED",
            "NARROW_NOVEL_INTERSECTION_ONLY",
            "SCOOPED_DO_NOT_CLAIM_NOVEL",
            "EXPLORATORY_CLUSTERED_UNITS",
            "0.7588",
            "0.4475",
            "0.5775",
            "-18.13",
            "+31.13",
            "0.7912",
            "+0.7049",
            "80.0625 KiB",
            "11.6013",
            "certifies_zero_unknowns: false",
        ):
            self.assertIn(
                expected, self.readme_text, f"README missing {expected}"
            )
            self.assertIn(
                expected, self.paper_text, f"Paper missing {expected}"
            )
            self.assertIn(
                expected, self.top_text, f"Top-Page Summary missing {expected}"
            )

        for html_name, html_txt in (
            ("index.html", self.root_html),
            ("audio_demos/index.html", self.audio_html),
        ):
            plain = html.unescape(html_txt)
            for expected in (
                "FALSIFIED_OR_KILLED",
                "NARROW_NOVEL_INTERSECTION_ONLY",
                "SCOOPED_DO_NOT_CLAIM_NOVEL",
                "EXPLORATORY_CLUSTERED_UNITS",
                "0.7588",
                "44.75 percent",
                "0.5775",
                "-18.13 pp",
                "+31.13 pp",
                "0.7912",
                "+0.7049",
                "80.0625 KiB",
                "11.6013",
                "certifies_zero_unknowns: false",
            ):
                self.assertIn(
                    expected, plain, f"{html_name} missing {expected}"
                )

            # KPI card label -> value pairing in HTML
            kpi_pairs = re.findall(
                r'<div class="label">(.*?)</div>'
                r'\s*<div class="val">(.*?)</div>',
                html_txt,
                re.S,
            )
            kpi_map = {
                html.unescape(k).strip(): html.unescape(v).strip()
                for k, v in kpi_pairs
            }
            self.assertEqual(
                kpi_map.get("ARM_2 31D Lorentz (T2)"),
                fmt_dec(
                    self.arm_rows["ARM_2_CT08_LORENTZ"]["task2_phon_acc"], 4
                ),
            )
            self.assertEqual(kpi_map.get("50/50 Dilution Delta"), "-18.13 pp")
            self.assertEqual(kpi_map.get("2D Min Recall@10 Loss"), "68.98%")
            self.assertEqual(
                kpi_map.get("L19 PanPhon AUROC"),
                fmt_dec(
                    self.depth_rows["L19_ZONE2B"]["phon_k8_macro_auroc"], 4
                ),
            )
            self.assertEqual(
                kpi_map.get("Classical Pullback L07→L15"), "r = +0.7049"
            )

            # Row-aligned HTML Demo 1, Demo 2, and Demo 3 checks.
            reconcile_html_demo_tables(
                html_txt, html_name, self.lex_rows, self.manifest
            )

            # Negative controls on HTML tables MUST fail reconciliation.
            flipped_pass = html_txt.replace(
                '<span class="badge pass">PASS</span>',
                '<span class="badge fail">FAIL</span>',
                1,
            )
            with self.assertRaises(AssertionError):
                reconcile_html_demo_tables(
                    flipped_pass,
                    f"{html_name}(flipped_pass)",
                    self.lex_rows,
                    self.manifest,
                )
            bad_count = html_txt.replace(
                "FIT Cell <code>15</code> (n=10)",
                "FIT Cell <code>15</code> (n=55)",
                1,
            )
            with self.assertRaises(AssertionError):
                reconcile_html_demo_tables(
                    bad_count,
                    f"{html_name}(bad_count)",
                    self.lex_rows,
                    self.manifest,
                )
            swapped_fmt = html_txt.replace(
                "491/1079 vs 557/1545 Hz", "557/1545 vs 491/1079 Hz", 1
            )
            with self.assertRaises(AssertionError):
                reconcile_html_demo_tables(
                    swapped_fmt,
                    f"{html_name}(swapped_fmt)",
                    self.lex_rows,
                    self.manifest,
                )
            swapped_d3 = html_txt.replace(
                "<td><code>0.9335</code></td>",
                "<td><code>__TMP__</code></td>",
                1,
            )
            swapped_d3 = swapped_d3.replace(
                "<td><code>0.6368</code></td>",
                "<td><code>0.9335</code></td>",
                1,
            )
            swapped_d3 = swapped_d3.replace(
                "<td><code>__TMP__</code></td>",
                "<td><code>0.6368</code></td>",
                1,
            )
            with self.assertRaises(AssertionError):
                reconcile_html_demo_tables(
                    swapped_d3,
                    f"{html_name}(swapped_d3)",
                    self.lex_rows,
                    self.manifest,
                )
            reordered_d3 = (
                html_txt.replace("397396", "__TMP_ID__", 1)
                .replace("391753", "397396", 1)
                .replace("__TMP_ID__", "391753", 1)
            )
            with self.assertRaises(AssertionError):
                reconcile_html_demo_tables(
                    reordered_d3,
                    f"{html_name}(reordered_d3)",
                    self.lex_rows,
                    self.manifest,
                )

    def test_04_wav_integrity_durations_and_manifest_hashes(self) -> None:
        """Verify all 9 WAV tracks, durations, RMS levels, and SHA-256."""
        wavs = sorted(AUDIO_DIR.glob("*.wav"))
        self.assertEqual(len(wavs), 9, f"Expected 9 WAVs, got {len(wavs)}")

        track_meta: dict[str, tuple[str, str, dict]] = {}
        for d in self.manifest["demos"]:
            for key in ("full_track", "show_only_track"):
                t = d[key]
                if t is not None:
                    track_meta[t["file"]] = (d["demo_id"], key, t)
        self.assertEqual(len(track_meta), 9)

        for wav_path in wavs:
            samples, sr, ch, bits, nframes = read_wav_pcm16_mono(wav_path)
            self.assertEqual(sr, 22050)
            self.assertEqual(ch, 1)
            self.assertEqual(bits, 16)
            self.assertEqual(len(samples), nframes)
            self.assertTrue(np.all(np.isfinite(samples)))
            dur = nframes / float(sr)
            self.assertGreater(dur, 3.0)
            peak = float(np.max(np.abs(samples)))
            rms = float(np.sqrt(np.mean(samples * samples)))
            peak_db = 20.0 * math.log10(max(peak, 1e-12))
            rms_db = 20.0 * math.log10(max(rms, 1e-12))
            self.assertLessEqual(peak_db, 0.0)
            self.assertGreater(rms_db, -45.0)
            self.assertLess(float(np.mean(np.abs(samples) >= 0.999)), 0.001)

            _, track_key, tmeta = track_meta[wav_path.name]
            self.assertEqual(
                sha256_file(wav_path),
                tmeta["sha256"],
                f"SHA mismatch {wav_path.name}",
            )
            self.assertEqual(int(tmeta["num_frames"]), nframes)
            self.assertEqual(tmeta["duration_s"], round(dur, 3))
            dur_2dp = str(
                (Decimal(nframes) / Decimal(sr)).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
            )
            rms_2dp = f"{rms_db:.2f}"
            if track_key == "full_track":
                expected_link = (
                    f"[{wav_path.name}](audio_demos/{wav_path.name}) "
                    f"(`{dur_2dp} s`, `{rms_2dp} dBFS`)"
                )
                self.assertIn(expected_link, self.readme_text)
                self.assertIn(expected_link, self.paper_text)
            else:
                expected_link = (
                    f"[{wav_path.name}](audio_demos/{wav_path.name}) "
                    f"(`{dur_2dp} s`)"
                )
                self.assertIn(expected_link, self.readme_text)
                self.assertIn(expected_link, self.paper_text)

        for name, txt in (
            ("README", self.readme_text),
            ("PAPER", self.paper_text),
            ("TOP_PAGE", self.top_text),
            ("ROOT_HTML", self.root_html),
            ("AUDIO_HTML", self.audio_html),
        ):
            self.assertNotIn(
                "125.25 s",
                txt,
                f"Stale double-rounded Demo 1 duration in {name}",
            )
            self.assertNotIn(
                "97.1%",
                txt,
                f"Stale double-rounded Demo 4B autocorr % in {name}",
            )

    def test_05_png_crc_300dpi_and_zero_text_metadata(self) -> None:
        """Verify all 5 PNGs for CRC32, zero text chunks, and 300-DPI pHYs."""
        figs_by_file = {
            f["file"]: f["sha256"] for f in self.manifest["figures"]
        }
        self.assertEqual(len(figs_by_file), 4)
        for rel, exp_sha in figs_by_file.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing figure {rel}")
            self.assertEqual(
                sha256_file(p), exp_sha, f"Figure SHA mismatch {rel}"
            )
            ok, errs, phys = verify_png_chunks(p)
            self.assertTrue(ok, f"PNG verification failed for {rel}: {errs}")
            if "fig3_" in rel or "fig4_" in rel:
                self.assertIsNotNone(phys, f"Missing pHYs DPI chunk in {rel}")
                assert phys is not None
                self.assertTrue(
                    11810 <= phys[0] <= 11812,
                    f"{rel} x ppm not 300 DPI: {phys[0]}",
                )
                self.assertTrue(
                    11810 <= phys[1] <= 11812,
                    f"{rel} y ppm not 300 DPI: {phys[1]}",
                )

        logo = AUDIO_DIR / "atlas-logo.png"
        ok, errs, _ = verify_png_chunks(logo)
        self.assertTrue(ok, f"Logo PNG check failed: {errs}")

    def test_06_all_html_and_markdown_links_resolve(self) -> None:
        """Verify all relative HTML/Markdown links resolve with zero CDNs."""
        html_docs = (
            (REPO_ROOT / "index.html", self.root_html),
            (AUDIO_DIR / "index.html", self.audio_html),
        )
        for html_path, txt in html_docs:
            base = html_path.parent
            attrs = re.findall(r'(?:src|href)="([^"]+)"', txt)
            self.assertGreater(len(attrs), 15)
            for attr in attrs:
                self.assertFalse(
                    attr.startswith(("http://", "https://", "//")),
                    f"External link {attr} in {html_path}",
                )
                if attr.startswith("#"):
                    continue
                resolved = (base / attr).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken HTML asset {attr!r} in "
                    f"{html_path.relative_to(REPO_ROOT)}",
                )
            for _, track_path in re.findall(
                r"switchTrack\('([^']+)',\s*'([^']+)'", txt
            ):
                resolved = (base / track_path).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken JS track {track_path!r} in "
                    f"{html_path.relative_to(REPO_ROOT)}",
                )

        for md_name in (
            "README.md",
            "ACKNOWLEDGEMENTS.md",
            "RELATED_RESEARCHERS.md",
            "PAPER_UNIFIED_LINGUISTICS_MVP.md",
            "TOP_PAGE_SUMMARY.md",
        ):
            p = REPO_ROOT / md_name
            txt = p.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", txt):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                if not target or target == "SHA256SUMS.txt":
                    continue
                resolved = (p.parent / target).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken markdown link {target!r} in {md_name}",
                )

    def test_07_bibliography_95_refs_and_audit_coverage(self) -> None:
        """Verify 95 alphabetical references and full Codex/Gemini coverage."""
        body, ref_part = self.paper_text.split("## 7. References")
        ref_sec = ref_part.split("\n---\n")[0].strip()
        ref_entries = [
            x.strip()
            for x in ref_sec.split("\n\n")
            if not x.startswith("*(")
        ]
        self.assertEqual(
            len(ref_entries), 95, f"Expected 95 refs, got {len(ref_entries)}"
        )

        def _sort_key(entry: str) -> tuple[tuple[str, ...], str]:
            """Extract alphabetical author-surname and year sort key.

            Args:
                entry: Formatted bibliography entry string.

            Returns:
                Tuple ``(surname_tokens, year_str)``.
            """
            head = entry.split(".")[0]
            if "(mononymous)" in head:
                sur = head.split("(mononymous)")[0].strip()
            else:
                sur = head.split(",")[0].strip()
            s = (
                unicodedata.normalize("NFKD", sur)
                .encode("ascii", "ignore")
                .decode()
                .lower()
            )
            yr_match = re.search(r"\b(19|20)\d{2}[a-z]?\b", entry)
            assert yr_match is not None
            return (tuple(s.split()), yr_match.group(0))

        keys = [_sort_key(e) for e in ref_entries]
        for i in range(len(keys) - 1):
            self.assertLessEqual(
                keys[i],
                keys[i + 1],
                f"Out of order: {keys[i]} > {keys[i + 1]}",
            )

        self.assertEqual(
            len(self.audit_codex["mandatory_citations_for_paper"]), 56
        )
        self.assertEqual(
            len(self.audit_gemini["mandatory_citations_for_paper"]), 53
        )
        ref_clean = re.sub(r"[^a-z0-9]+", " ", ref_sec.lower())
        for aname, audit in (
            ("codex", self.audit_codex),
            ("gemini", self.audit_gemini),
        ):
            for item in audit["mandatory_citations_for_paper"]:
                url = (
                    (item.get("url_or_doi") or item.get("url") or "")
                    .strip()
                    .lower()
                    .rstrip("/")
                )
                title = re.sub(
                    r"[^a-z0-9]+", " ", (item.get("title") or "").lower()
                ).strip()
                found = (bool(url) and url in ref_sec.lower()) or (
                    len(title) >= 12 and title[:30] in ref_clean
                )
                self.assertTrue(
                    found,
                    f"Missing {aname} mandatory ref: {item.get('title')}",
                )

        for entry in ref_entries:
            head = entry.split(".")[0]
            if "(mononymous)" in head:
                sur = head.split("(mononymous)")[0].strip()
            else:
                sur = head.split(",")[0].strip()
            yr_match = re.search(r"\b(19|20)\d{2}[a-z]?\b", entry)
            assert yr_match is not None
            yr = yr_match.group(0)
            self.assertIn(sur, body, f"Uncited author {sur}")
            self.assertIn(yr, body, f"Uncited year {yr} for {sur}")
            self.assertIn(
                entry,
                self.rel_text,
                f"Missing reference in RELATED_RESEARCHERS.md: {entry[:60]}",
            )

    def test_08_cpu_arm3_rosetta8_slice_and_fit_only_prototype_isolation(
        self,
    ) -> None:
        """Verify FIT-only prototype isolation and OOD Rosetta-8 alignment."""
        fp = self.fit_protos
        w = self.arm3_witness
        self.assertEqual(
            self.manifest["fit_prototype_provenance"]["sha256"],
            sha256_file(AUDIO_DIR / "fit_only_cell_prototypes.json"),
        )
        self.assertEqual(
            self.manifest["arm3_feature_witness"]["sha256"],
            sha256_file(AUDIO_DIR / "arm3_blackwell_feature_witness.json"),
        )
        self.assertEqual(
            self.manifest["sealed_source_provenance"]["per_lexeme_csv_sha256"],
            sha256_file(DATA_DIR / "per_lexeme_ood_predictions.csv"),
        )
        self.assertEqual(
            self.manifest["sealed_source_provenance"]["results_json_sha256"],
            sha256_file(DATA_DIR / "qmd_rosetta_results.json"),
        )

        fit_lex_ids = [int(x) for x in w["fit_lex_ids"]]
        ood_lex_ids = [int(x) for x in w["ood_lex_ids"]]
        self.assertEqual(len(fit_lex_ids), 800)
        self.assertEqual(len(ood_lex_ids), 800)
        self.assertEqual(len(set(fit_lex_ids) & set(ood_lex_ids)), 0)
        self.assertEqual(set(ood_lex_ids), set(self.lex_rows.keys()))
        self.assertEqual(
            len(set(w["fit_family_ids"]) & set(w["ood_family_ids"])), 0
        )
        self.assertEqual(
            w["rosetta8_indices"],
            [1150, 7196, 6321, 1658, 1745, 136, 6044, 1177],
        )
        self.assertEqual(
            w["model_weight_digest_sha256"],
            self.r1_results["silicon_and_model"]["pre_weight_digest"][
                "sha256"
            ],
        )

        # Pure-CPU FIT standardization & 64/64 centroid Rosetta-8 slice check.
        ro8_fit = np.array(w["rosetta8_fit_800x8"], dtype=np.float64)
        ro8_ood = np.array(w["rosetta8_ood_800x8"], dtype=np.float64)
        centroids = np.array(
            w["arm3_kmeans_centroids_64x39"], dtype=np.float64
        )
        self.assertEqual(ro8_fit.shape, (800, 8))
        self.assertEqual(ro8_ood.shape, (800, 8))
        self.assertEqual(centroids.shape, (64, 39))
        self.assertTrue(
            np.all(np.isfinite(ro8_fit))
            and np.all(np.isfinite(ro8_ood))
            and np.all(np.isfinite(centroids))
        )

        mu_b = ro8_fit.mean(axis=0)
        sd_b = np.maximum(ro8_fit.std(axis=0), 1e-6)
        mu_ref = np.array(w["block_fuse_stats"]["rosetta8_mu_8"])
        sd_ref = np.array(w["block_fuse_stats"]["rosetta8_sd_8"])
        self.assertLess(float(np.max(np.abs(mu_b - mu_ref))), 1e-12)
        self.assertLess(float(np.max(np.abs(sd_b - sd_ref))), 1e-12)
        self.assertAlmostEqual(
            float(w["block_fuse_stats"]["rosetta8_scale_inv_sqrt_8"]),
            1.0 / math.sqrt(8.0),
            places=12,
        )
        z_ro8_fit = (
            (ro8_fit - mu_b[None, :]) / sd_b[None, :]
        ) / math.sqrt(8.0)

        fit_idx = {lid: i for i, lid in enumerate(fit_lex_ids)}
        fit_set = set(fit_lex_ids)
        ood_set = set(ood_lex_ids)

        total_cells = 0
        for arm_key in (
            "ARM_1_FLAT_BPE",
            "ARM_2_CT08_LORENTZ",
            "ARM_3_QMD_ROSETTA_TOPO",
        ):
            adata = fp["arms"][arm_key]
            seen_fit: list[int] = []
            for c in range(64):
                members = [
                    int(x) for x in adata["cell_fit_member_lex_ids"][str(c)]
                ]
                self.assertTrue(set(members).issubset(fit_set))
                self.assertEqual(len(set(members) & ood_set), 0)
                seen_fit.extend(members)
                proto = np.array(
                    adata["cell_fit_panphon_proto"][str(c)], dtype=np.float64
                )
                self.assertEqual(proto.shape, (24,))
                self.assertTrue(np.all(np.isfinite(proto)))
                if arm_key == "ARM_3_QMD_ROSETTA_TOPO":
                    self.assertGreater(
                        len(members), 0, f"Empty ARM_3 FIT cluster {c}"
                    )
                    ro8_mean = z_ro8_fit[[fit_idx[m] for m in members]].mean(
                        axis=0
                    )
                    diff = float(
                        np.max(np.abs(ro8_mean - centroids[c, 31:39]))
                    )
                    self.assertLess(
                        diff,
                        1e-12,
                        f"ARM_3 centroid Rosetta-8 slice mismatch on cell "
                        f"{c}: {diff}",
                    )
                total_cells += 1
            self.assertEqual(
                len(seen_fit), 800, f"{arm_key} FIT partition size != 800"
            )
            self.assertEqual(
                set(seen_fit), fit_set, f"{arm_key} FIT partition incomplete"
            )
        self.assertEqual(total_cells, 192)

        # Independent ID-keyed 800/800 OOD Rosetta-8 slice check + controls.
        arm3_ood_codes = np.array(
            [int(self.lex_rows[lid]["arm3_code"]) for lid in ood_lex_ids],
            dtype=np.int64,
        )
        verify_arm3_ood_rosetta8_slice(
            ood_lex_ids, ro8_ood, mu_b, sd_b, centroids, arm3_ood_codes
        )

        within_cell_rot = ro8_ood.copy()
        for c in range(64):
            idxs = np.where(arm3_ood_codes == c)[0]
            if len(idxs) > 1:
                within_cell_rot[idxs] = np.roll(
                    within_cell_rot[idxs], 1, axis=0
                )
        with self.assertRaises(AssertionError):
            verify_arm3_ood_rosetta8_slice(
                ood_lex_ids,
                within_cell_rot,
                mu_b,
                sd_b,
                centroids,
                arm3_ood_codes,
            )
        tiny_delta = ro8_ood.copy()
        tiny_delta[0, 0] += 1e-9
        with self.assertRaises(AssertionError):
            verify_arm3_ood_rosetta8_slice(
                ood_lex_ids, tiny_delta, mu_b, sd_b, centroids, arm3_ood_codes
            )
        single_zero = ro8_ood.copy()
        single_zero[0] = 0.0
        with self.assertRaises(AssertionError):
            verify_arm3_ood_rosetta8_slice(
                ood_lex_ids, single_zero, mu_b, sd_b, centroids, arm3_ood_codes
            )
        with self.assertRaises(AssertionError):
            verify_arm3_ood_rosetta8_slice(
                ood_lex_ids,
                np.zeros_like(ro8_ood),
                mu_b,
                sd_b,
                centroids,
                arm3_ood_codes,
            )
        with self.assertRaises(AssertionError):
            verify_arm3_ood_rosetta8_slice(
                ood_lex_ids,
                ro8_ood[::-1],
                mu_b,
                sd_b,
                centroids,
                arm3_ood_codes,
            )

        # Blackwell sm_120 full-39D witness summary & Demo 1/2 reconciliation.
        vs = w["verification_summary"]
        self.assertEqual(vs["fit_code_match_800"], 800)
        self.assertEqual(vs["ood_code_match_800"], 800)
        self.assertEqual(vs["ood_task2_match_800"], 800)
        self.assertEqual(vs["nearest_centroid_equals_kmeans_fit_800"], 800)
        self.assertEqual(vs["nearest_centroid_equals_kmeans_ood_800"], 800)

        demos = {d["demo_id"]: d for d in self.manifest["demos"]}
        for item in demos["demo1"]["lexemes"]:
            sr = self.lex_rows[int(item["lex_id"])]
            self.assertEqual(int(sr["arm1_code"]), int(item["arm1_code"]))
            self.assertEqual(int(sr["arm2_code"]), int(item["arm2_code"]))
            self.assertEqual(int(sr["arm1_t2"]), 0)
            self.assertEqual(int(sr["arm2_t2"]), 1)
            self.assertLess(item["cos_target_arm2_fit_cell"], 0.9999)
        for item in demos["demo2"]["lexemes"]:
            sr = self.lex_rows[int(item["lex_id"])]
            self.assertEqual(int(sr["arm2_code"]), int(item["arm2_code"]))
            self.assertEqual(int(sr["arm3_code"]), int(item["arm3_code"]))
            self.assertEqual(int(sr["arm2_t2"]), 1)
            self.assertEqual(int(sr["arm3_t2"]), 0)
            self.assertLess(item["cos_target_arm2_fit_cell"], 0.9999)

    def test_09_demo4b_on_disk_f0_staircase_accuracy(self) -> None:
        """Verify Demo 4B staircase F0 quantization via autocorr and YIN."""
        d4 = {d["demo_id"]: d for d in self.manifest["demos"]}["demo4"]
        grid = np.array(d4["staircase_grid_hz"], dtype=np.float64)
        self.assertEqual(len(grid), 4)
        wav_full, sr, ch, bits, _ = read_wav_pcm16_mono(
            AUDIO_DIR / d4["full_track"]["file"]
        )
        self.assertEqual((sr, ch, bits), (22050, 1, 16))

        cues = {c["role"]: c for c in d4["transcript_cues"]}
        c_nat = cues["Pair B Natural Speech Stimulus"]
        c_stp = cues["Pair B 4-Level Quantized Speech Stimulus"]
        seg_nat = wav_full[
            int(round(c_nat["start_s"] * sr)) : int(round(c_nat["end_s"] * sr))
        ]
        seg_stp = wav_full[
            int(round(c_stp["start_s"] * sr)) : int(round(c_stp["end_s"] * sr))
        ]

        f0v = d4["f0_verification"]
        for key, fn in (
            ("autocorr_verification", estimate_f0_autocorr),
            ("yin_verification", estimate_f0_yin),
        ):
            f_nat = fn(seg_nat, sr=sr)
            f_stp = fn(seg_stp, sr=sr)
            v_nat = f_nat[np.isfinite(f_nat)]
            v_stp = f_stp[np.isfinite(f_stp)]
            cents_nat = np.min(
                np.abs(1200.0 * np.log2(v_nat[:, None] / grid[None, :])),
                axis=1,
            )
            cents_stp = np.min(
                np.abs(1200.0 * np.log2(v_stp[:, None] / grid[None, :])),
                axis=1,
            )

            exp_nat = f0v[key]["original"]
            exp_stp = f0v[key]["quantized"]
            self.assertEqual(
                len(v_stp),
                int(exp_stp["voiced_frames"]),
                f"{key} quantized frame count drift",
            )
            self.assertEqual(
                int(np.sum(cents_stp <= 50.0)),
                int(exp_stp["within_50_cents"]),
            )
            self.assertAlmostEqual(
                float(np.median(cents_stp)),
                float(exp_stp["median_cents_err"]),
                delta=0.05,
            )
            self.assertGreater(len(v_nat), 200)
            self.assertLess(100.0 * float(np.mean(cents_nat <= 50.0)), 35.0)
            self.assertGreaterEqual(
                100.0 * float(np.mean(cents_stp <= 50.0)), 95.0
            )
            self.assertLessEqual(float(np.median(cents_stp)), 10.0)
            self.assertLess(
                float(np.median(cents_stp)), float(np.median(cents_nat)) * 0.2
            )
            for st in (exp_nat, exp_stp):
                w_cnt = int(st["within_50_cents"])
                n_cnt = int(st["voiced_frames"])
                p_dec = str(
                    (Decimal(100 * w_cnt) / Decimal(n_cnt)).quantize(
                        Decimal("0.1"), rounding=ROUND_HALF_UP
                    )
                )
                self.assertEqual(
                    f"{round(100.0 * w_cnt / float(n_cnt), 1):.1f}", p_dec
                )

    def test_10_top_page_word_cap_and_house_style(self) -> None:
        """Verify TOP_PAGE_SUMMARY <= 400 words and banned-style absence."""
        self.assertLessEqual(len(self.top_text.split()), 400)
        self.assertLessEqual(len(re.findall(r"\S+", self.top_text)), 400)
        self.assertLessEqual(
            len(re.findall(r"[A-Za-z0-9]+", self.top_text)), 400
        )

        for name, txt in (
            ("README", self.readme_text),
            ("PAPER", self.paper_text),
            ("TOP_PAGE", self.top_text),
            ("ROOT_HTML", self.root_html),
            ("AUDIO_HTML", self.audio_html),
        ):
            low = txt.lower()
            for pat in BANNED_STYLE_PATTERNS:
                self.assertIsNone(
                    re.search(pat, low),
                    f"Banned style pattern {pat!r} found in {name}",
                )

    def test_11_sha256sums_file_when_present(self) -> None:
        """Verify every entry in SHA256SUMS.txt matches disk byte-for-byte."""
        sums_path = REPO_ROOT / "SHA256SUMS.txt"
        if not sums_path.exists():
            return
        lines = [
            ln.strip()
            for ln in sums_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertGreaterEqual(len(lines), 30)
        for ln in lines:
            digest, rel = re.split(r"\s+", ln, maxsplit=1)
            rel = rel.removeprefix("./")
            target = REPO_ROOT / rel
            self.assertTrue(
                target.is_file(), f"SHA256SUMS entry missing on disk: {rel}"
            )
            self.assertEqual(
                sha256_file(target),
                digest,
                f"SHA256SUMS mismatch for {rel}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
