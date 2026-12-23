#!/usr/bin/env python3
"""Audit Stage 3 pages for missing or unusable VLM panel output."""

import argparse
import csv
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
ALIGNMENT_CSV = ROOT / "documentation" / "plots" / "stage3_alignment_summary.csv"
EMBEDDING_CSV = ROOT / "documentation" / "plots" / "umap_stage3_pages.csv"
VLM_CACHE = Path(r"E:\vlm_cache")
DEFAULT_OUTPUT_DIR = ROOT / "documentation" / "plots" / "vlm_failure_audit"
STATUSES = (
    "usable_panel_output",
    "summary_only",
    "no_structured_panels",
    "panels_without_usable_boxes",
    "cache_missing",
    "invalid_json",
    "invalid_payload",
)
PAGE_FIELDS = (
    "sequence_index",
    "canonical_id",
    "cluster_id",
    "embedded_panel_count",
    "rcnn_panels",
    "raw_delta",
    "valid_count_delta",
    "raw_delta_bucket",
    "raw_vlm_panel_entries",
    "usable_panel_entries",
    "output_status",
    "failure_reason",
    "summary_present",
    "cache_path",
)
TASK = Tuple[int, str, str, float, float, str]


def delta_bucket(value: float) -> str:
    if not math.isfinite(value):
        return "unavailable"
    if value <= -7:
        return "<= -7"
    if value >= 7:
        return ">= +7"
    if value == 0:
        return "0"
    return f"{int(value):+d}"


def _cache_path(cache_root: Path, canonical_id: str) -> Path:
    canonical = PurePosixPath(canonical_id)
    if canonical.is_absolute() or any(part in {"", ".", ".."} for part in canonical.parts):
        raise ValueError(f"Unsafe canonical_id: {canonical_id!r}")
    return Path(str(cache_root.joinpath(*canonical.parts)) + ".json")


def _has_summary(payload: Dict) -> bool:
    summary = payload.get("overall_summary")
    if not summary and isinstance(payload.get("summary"), dict):
        summary = payload["summary"].get("plot")
    return bool(str(summary or "").strip())


def _is_usable_box(box: object) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        y1, x1, y2, x2 = (float(value) for value in box)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (y1, x1, y2, x2)):
        return False
    # Stage 3 clips normalized boxes to the page before creating a crop.
    return x2 > x1 and y2 > y1 and x2 > 0 and y2 > 0 and x1 < 1000 and y1 < 1000


def _inspect_cache(cache_root: Path, canonical_id: str) -> Tuple[str, int, int, bool, str]:
    try:
        cache_path = _cache_path(cache_root, canonical_id)
    except ValueError:
        return "invalid_payload", 0, 0, False, ""
    if not cache_path.is_file():
        return "cache_missing", 0, 0, False, str(cache_path)

    try:
        with cache_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return "invalid_json", 0, 0, False, str(cache_path)
    if not isinstance(payload, dict):
        return "invalid_payload", 0, 0, False, str(cache_path)

    panels = payload.get("panels") or []
    if isinstance(panels, dict):
        panels = list(panels.values())
    if not isinstance(panels, list):
        panels = []

    usable_count = sum(
        1
        for panel in panels
        if isinstance(panel, dict) and _is_usable_box(panel.get("box_2d"))
    )
    summary_present = _has_summary(payload)
    if usable_count:
        status = "usable_panel_output"
    elif panels:
        status = "panels_without_usable_boxes"
    elif summary_present:
        status = "summary_only"
    else:
        status = "no_structured_panels"
    return status, len(panels), usable_count, summary_present, str(cache_path)


def _audit_task(task: TASK, cache_root: Path) -> Dict:
    sequence_index, canonical_id, cluster_id, embedded_count, rcnn_count, raw_delta_bucket = task
    status, raw_entries, usable_entries, summary_present, cache_path = _inspect_cache(
        cache_root, canonical_id
    )
    raw_delta = embedded_count - rcnn_count
    delta_for_output = (
        int(raw_delta)
        if math.isfinite(raw_delta) and raw_delta.is_integer()
        else raw_delta
    )
    return {
        "sequence_index": sequence_index,
        "canonical_id": canonical_id,
        "cluster_id": cluster_id,
        "embedded_panel_count": embedded_count,
        "rcnn_panels": rcnn_count,
        "raw_delta": delta_for_output,
        "valid_count_delta": delta_for_output if status == "usable_panel_output" else "",
        "raw_delta_bucket": raw_delta_bucket,
        "raw_vlm_panel_entries": raw_entries,
        "usable_panel_entries": usable_entries,
        "output_status": status,
        "failure_reason": "" if status == "usable_panel_output" else status,
        "summary_present": summary_present,
        "cache_path": cache_path,
    }


def _iter_tasks(joined: pd.DataFrame) -> Iterable[TASK]:
    for row in joined.itertuples(index=False):
        sequence_index = int(row.sequence_index)
        cluster = "unclustered" if pd.isna(row.cluster_id) else str(int(row.cluster_id))
        embedded_count = float(row.embedded_panel_count)
        rcnn_count = float(row.rcnn_panels)
        raw_delta = embedded_count - rcnn_count
        yield (
            sequence_index,
            str(row.canonical_id),
            cluster,
            embedded_count,
            rcnn_count,
            delta_bucket(raw_delta),
        )


def load_tasks(
    alignment_path: Path, embedding_path: Path, limit: int = None
) -> Tuple[int, Iterable[TASK]]:
    alignment_columns = [
        "sequence_index",
        "cluster_id",
        "vlm_panels",
        "rcnn_panels",
        "canonical_id",
    ]
    embedding_columns = ["page_index", "cluster_id", "panel_count", "canonical_id"]
    alignment = pd.read_csv(alignment_path, usecols=alignment_columns)
    embedding = pd.read_csv(embedding_path, usecols=embedding_columns)

    if alignment["sequence_index"].duplicated().any():
        raise ValueError("Duplicate sequence_index values in alignment CSV.")
    if embedding["page_index"].duplicated().any():
        raise ValueError("Duplicate page_index values in embedding CSV.")

    embedding = embedding.rename(
        columns={
            "page_index": "sequence_index",
            "cluster_id": "embedding_cluster_id",
            "panel_count": "embedded_panel_count",
            "canonical_id": "embedding_canonical_id",
        }
    )
    joined = alignment.merge(
        embedding, on="sequence_index", how="left", validate="one_to_one"
    )
    mismatched_ids = joined["embedding_canonical_id"].notna() & (
        joined["canonical_id"] != joined["embedding_canonical_id"]
    )
    if mismatched_ids.any():
        examples = joined.loc[
            mismatched_ids, ["sequence_index", "canonical_id", "embedding_canonical_id"]
        ].head(5)
        raise ValueError(
            "Page-index join matched different canonical IDs:\n"
            f"{examples.to_string(index=False)}"
        )

    joined["cluster_id"] = joined["embedding_cluster_id"].fillna(joined["cluster_id"])
    if limit is not None:
        joined = joined.head(limit)

    for column in ("sequence_index", "cluster_id", "embedded_panel_count", "rcnn_panels"):
        joined[column] = pd.to_numeric(joined[column], errors="coerce")

    return len(joined), _iter_tasks(joined)


def _write_aggregates(
    output_dir: Path,
    cluster_counts: Counter,
    delta_counts: Counter,
    valid_delta_counts: Counter,
) -> None:
    cluster_fields = ["cluster_id", "pages", "failed_pages", "failure_rate"] + list(STATUSES)
    with (output_dir / "vlm_failures_by_cluster.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=cluster_fields)
        writer.writeheader()
        for cluster in sorted({key[0] for key in cluster_counts}, key=str):
            counts = {status: cluster_counts[(cluster, status)] for status in STATUSES}
            total = sum(counts.values())
            failed = total - counts["usable_panel_output"]
            writer.writerow(
                {
                    "cluster_id": cluster,
                    "pages": total,
                    "failed_pages": failed,
                    "failure_rate": failed / total if total else 0,
                    **counts,
                }
            )

    delta_fields = [
        "cluster_id",
        "raw_delta_bucket",
        "pages",
        "failed_pages",
        "failure_rate",
    ] + list(STATUSES)
    with (output_dir / "vlm_failures_by_cluster_and_delta.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=delta_fields)
        writer.writeheader()
        keys = sorted(
            {(cluster, bucket) for cluster, bucket, _ in delta_counts},
            key=lambda key: (str(key[0]), key[1]),
        )
        for cluster, bucket in keys:
            counts = {status: delta_counts[(cluster, bucket, status)] for status in STATUSES}
            total = sum(counts.values())
            failed = total - counts["usable_panel_output"]
            writer.writerow(
                {
                    "cluster_id": cluster,
                    "raw_delta_bucket": bucket,
                    "pages": total,
                    "failed_pages": failed,
                    "failure_rate": failed / total if total else 0,
                    **counts,
                }
            )

    valid_fields = [
        "cluster_id",
        "valid_delta_bucket",
        "usable_pages",
        "percent_of_cluster_usable_pages",
    ]
    with (output_dir / "vlm_valid_count_deltas_by_cluster.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=valid_fields)
        writer.writeheader()
        for cluster, bucket in sorted(
            valid_delta_counts, key=lambda key: (str(key[0]), key[1])
        ):
            usable_pages = cluster_counts[(cluster, "usable_panel_output")]
            count = valid_delta_counts[(cluster, bucket)]
            writer.writerow(
                {
                    "cluster_id": cluster,
                    "valid_delta_bucket": bucket,
                    "usable_pages": count,
                    "percent_of_cluster_usable_pages": (
                        100 * count / usable_pages if usable_pages else 0
                    ),
                }
            )

    delta_order = ["<= -7"] + [f"{value:+d}" for value in range(-6, 0)] + ["0"]
    delta_order += [f"{value:+d}" for value in range(1, 7)] + [">= +7", "unavailable"]
    clusters = sorted({key[0] for key in delta_counts}, key=str)
    values = []
    for cluster in clusters:
        row = []
        for bucket in delta_order:
            counts = [delta_counts[(cluster, bucket, status)] for status in STATUSES]
            total = sum(counts)
            failed = total - counts[STATUSES.index("usable_panel_output")]
            row.append(100 * failed / total if total else np.nan)
        values.append(row)
    heatmap = pd.DataFrame(values, index=clusters, columns=delta_order)
    fig, ax = plt.subplots(figsize=(16, max(5, len(clusters) * 0.55)))
    sns.heatmap(
        heatmap,
        cmap="magma",
        vmin=0,
        vmax=100,
        linewidths=0.15,
        cbar_kws={"label": "VLM output failures (%)"},
        ax=ax,
    )
    ax.set_title("VLM panel-output failure rate by embedding cluster and stored-count delta")
    ax.set_xlabel("Stored VLM - R-CNN panel-count bucket")
    ax.set_ylabel("Embedding cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "failure_rate_by_cluster_and_delta.png", dpi=180)
    plt.close(fig)


def run_audit(
    tasks: Iterable[TASK],
    cache_root: Path,
    output_dir: Path,
    workers: int,
    chunk_size: int = 2000,
) -> Tuple[int, Counter]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cluster_counts = Counter()
    delta_counts = Counter()
    valid_delta_counts = Counter()
    total = 0
    last_reported = 0
    batch: List[TASK] = []
    page_path = output_dir / "page_level_vlm_output_audit.csv"

    with page_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PAGE_FIELDS)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for task in tasks:
                batch.append(task)
                if len(batch) < chunk_size:
                    continue
                total += _write_batch(
                    executor,
                    writer,
                    batch,
                    cache_root,
                    cluster_counts,
                    delta_counts,
                    valid_delta_counts,
                )
                batch.clear()
                if total - last_reported >= 50_000:
                    print(f"Audited {total:,} pages...")
                    last_reported = total
            if batch:
                total += _write_batch(
                    executor,
                    writer,
                    batch,
                    cache_root,
                    cluster_counts,
                    delta_counts,
                    valid_delta_counts,
                )

    _write_aggregates(output_dir, cluster_counts, delta_counts, valid_delta_counts)
    status_totals = Counter(
        {
            status: sum(
                count for (_, observed_status), count in cluster_counts.items()
                if observed_status == status
            )
            for status in STATUSES
        }
    )
    return total, status_totals


def _write_batch(
    executor: ThreadPoolExecutor,
    writer: csv.DictWriter,
    batch: List[TASK],
    cache_root: Path,
    cluster_counts: Counter,
    delta_counts: Counter,
    valid_delta_counts: Counter,
) -> int:
    rows = executor.map(_audit_task, batch, [cache_root] * len(batch))
    count = 0
    for row in rows:
        writer.writerow(row)
        cluster = row["cluster_id"]
        bucket = row["raw_delta_bucket"]
        status = row["output_status"]
        cluster_counts[(cluster, status)] += 1
        delta_counts[(cluster, bucket, status)] += 1
        if status == "usable_panel_output":
            valid_delta_counts[(cluster, bucket)] += 1
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify VLM panel-output failures for all clustered Stage 3 pages."
    )
    parser.add_argument("--alignment-csv", type=Path, default=ALIGNMENT_CSV)
    parser.add_argument("--embedding-csv", type=Path, default=EMBEDDING_CSV)
    parser.add_argument("--vlm-cache", type=Path, default=VLM_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None, help="Audit only the first N rows.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.vlm_cache.is_dir():
        raise FileNotFoundError(f"VLM cache directory not found: {args.vlm_cache}")

    page_count, tasks = load_tasks(args.alignment_csv, args.embedding_csv, args.limit)
    print(f"Auditing {page_count:,} pages from {args.alignment_csv}")
    print(f"VLM cache: {args.vlm_cache}")
    print(f"Output directory: {args.output_dir}")
    total, status_totals = run_audit(tasks, args.vlm_cache, args.output_dir, args.workers)
    failed = total - status_totals["usable_panel_output"]
    summary_path = args.output_dir / "vlm_failure_audit_summary.txt"
    with summary_path.open("w", encoding="utf-8") as file:
        file.write(f"Pages audited: {total:,}\n")
        file.write(f"Usable panel output: {status_totals['usable_panel_output']:,}\n")
        file.write(f"Unusable or missing panel output: {failed:,} ({failed / total:.2%})\n\n")
        for status in STATUSES:
            file.write(f"{status}: {status_totals[status]:,}\n")
        file.write(
            "\nDelta buckets use the stored Stage 3 panel count minus R-CNN count. "
            "For failed pages, that stored count may be the Stage 3 dummy fallback "
            "of one; it is included only to show where failures appear in the "
            "original count-difference analysis, not as a valid VLM disagreement.\n"
        )
        file.write(
            "Usable boxes are identified by finite, nondegenerate normalized "
            "coordinates that intersect the normalized page extent. This matches "
            "the Stage 3 crop rule geometrically; it does not reopen each source image.\n"
        )

    print(f"Usable panel output: {status_totals['usable_panel_output']:,}")
    print(f"Failed/missing panel output: {failed:,} ({failed / total:.2%})")
    print(f"Saved page audit, summaries, and plot under: {args.output_dir}")


if __name__ == "__main__":
    main()
