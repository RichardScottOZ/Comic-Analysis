#!/usr/bin/env python3
"""Analyze panel-count disagreements within existing Stage 3 embedding clusters."""

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
ALIGNMENT_CSV = ROOT / "documentation" / "plots" / "stage3_alignment_summary.csv"
EMBEDDING_CSV = ROOT / "documentation" / "plots" / "umap_stage3_pages.csv"
DEFAULT_OUTPUT_DIR = ROOT / "documentation" / "plots" / "cluster_disagreement"


def load_joined_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Join alignment metrics to the saved embedding clusters by page index."""
    alignment = pd.read_csv(ALIGNMENT_CSV)
    embedding = pd.read_csv(EMBEDDING_CSV)

    required_alignment = {
        "sequence_index",
        "cluster_id",
        "vlm_panels",
        "rcnn_panels",
        "matched_panels",
        "vlm_only_panels",
        "rcnn_only_panels",
        "avg_match_iou",
        "canonical_id",
    }
    required_embedding = {
        "page_index",
        "cluster_id",
        "panel_count",
        "canonical_id",
        "umap_dim1",
        "umap_dim2",
    }
    missing_alignment = required_alignment.difference(alignment.columns)
    missing_embedding = required_embedding.difference(embedding.columns)
    if missing_alignment or missing_embedding:
        raise ValueError(
            "Unexpected input schema. "
            f"Missing alignment columns: {sorted(missing_alignment)}; "
            f"missing embedding columns: {sorted(missing_embedding)}"
        )

    if alignment["sequence_index"].duplicated().any():
        raise ValueError("Duplicate sequence_index values in alignment CSV.")
    if embedding["page_index"].duplicated().any():
        raise ValueError("Duplicate page_index values in embedding CSV.")

    embedding = embedding[
        [
            "page_index",
            "canonical_id",
            "cluster_id",
            "panel_count",
            "umap_dim1",
            "umap_dim2",
        ]
    ].rename(
        columns={
            "canonical_id": "embedding_canonical_id",
            "cluster_id": "embedding_cluster_id",
            "panel_count": "embedded_vlm_panels",
        }
    )

    joined = alignment.merge(
        embedding,
        left_on="sequence_index",
        right_on="page_index",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    clustered = joined[joined["_merge"] == "both"].copy()
    unclustered = joined[joined["_merge"] != "both"].copy()
    if clustered["embedding_cluster_id"].isna().any():
        raise ValueError("A joined embedding row has no cluster assignment.")

    bad_ids = clustered["canonical_id"] != clustered["embedding_canonical_id"]
    if bad_ids.any():
        example = clustered.loc[
            bad_ids, ["sequence_index", "canonical_id", "embedding_canonical_id"]
        ].head(5)
        raise ValueError(
            "Page-index join matched different canonical IDs. "
            f"Examples:\n{example.to_string(index=False)}"
        )

    bad_clusters = (
        clustered["cluster_id"].notna()
        & clustered["embedding_cluster_id"].notna()
        & (clustered["cluster_id"] != clustered["embedding_cluster_id"])
    )
    if bad_clusters.any():
        raise ValueError(
            f"{int(bad_clusters.sum())} pages have different cluster IDs in the "
            "alignment and embedding exports."
        )

    numeric_columns = [
        "vlm_panels",
        "rcnn_panels",
        "matched_panels",
        "vlm_only_panels",
        "rcnn_only_panels",
        "avg_match_iou",
        "embedded_vlm_panels",
        "embedding_cluster_id",
        "umap_dim1",
        "umap_dim2",
    ]
    for column in numeric_columns:
        clustered[column] = pd.to_numeric(clustered[column], errors="coerce")

    clustered["cluster_id"] = clustered["embedding_cluster_id"].astype(int)
    clustered["embedded_count_delta"] = (
        clustered["embedded_vlm_panels"] - clustered["rcnn_panels"]
    )
    clustered["absolute_embedded_count_delta"] = clustered[
        "embedded_count_delta"
    ].abs()
    clustered["exact_count_match"] = clustered["embedded_count_delta"] == 0
    clustered["no_box_matches"] = clustered["matched_panels"] == 0
    clustered["vlm_one_rcnn_multiple"] = (
        (clustered["embedded_vlm_panels"] == 1) & (clustered["rcnn_panels"] > 1)
    )
    clustered["raw_vlm_panel_entries"] = clustered["vlm_panels"]
    clustered["raw_entries_over_embedding_cap"] = (
        clustered["raw_vlm_panel_entries"] > 16
    )
    clustered["uncensored_count_delta"] = clustered["embedded_count_delta"].where(
        ~clustered["raw_entries_over_embedding_cap"]
    )
    clustered["uncensored_exact_count_match"] = (
        clustered["uncensored_count_delta"] == 0
    ).where(~clustered["raw_entries_over_embedding_cap"])
    clustered["uncensored_vlm_fewer"] = (
        clustered["uncensored_count_delta"] < 0
    ).where(~clustered["raw_entries_over_embedding_cap"])
    clustered["uncensored_vlm_more"] = (
        clustered["uncensored_count_delta"] > 0
    ).where(~clustered["raw_entries_over_embedding_cap"])

    conditions = [
        clustered["raw_entries_over_embedding_cap"],
        clustered["vlm_one_rcnn_multiple"],
        clustered["no_box_matches"]
        & (clustered["embedded_vlm_panels"] > 0)
        & (clustered["rcnn_panels"] > 0),
        clustered["absolute_embedded_count_delta"] >= 3,
        clustered["exact_count_match"] & (clustered["avg_match_iou"] < 0.5),
        clustered["exact_count_match"]
        & (clustered["matched_panels"] > 0)
        & (clustered["vlm_only_panels"] == 0)
        & (clustered["rcnn_only_panels"] == 0)
        & (clustered["avg_match_iou"] >= 0.7),
    ]
    categories = [
        "possible VLM cap (>16 raw entries)",
        "one VLM panel / multiple R-CNN",
        "no geometric matches",
        "count difference >= 3",
        "same count / low IoU",
        "agreement control",
    ]
    clustered["review_category"] = np.select(
        conditions, categories, default="other / partial disagreement"
    )

    return clustered, unclustered


def delta_bucket(value: float) -> str:
    if pd.isna(value):
        return "unavailable"
    if value <= -7:
        return "<= -7"
    if value >= 7:
        return ">= +7"
    if value == 0:
        return "0"
    return f"{int(value):+d}"


def summarize_clusters(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["matched_page_iou"] = data["avg_match_iou"].where(
        data["matched_panels"] > 0
    )
    data["unmatched_page_iou"] = data["avg_match_iou"]
    summary = (
        data.groupby("cluster_id")
        .agg(
            pages=("sequence_index", "size"),
            possible_vlm_cap_rate=("raw_entries_over_embedding_cap", "mean"),
            uncensored_pages=("uncensored_count_delta", "count"),
            exact_uncensored_count_match_rate=(
                "uncensored_exact_count_match",
                "mean",
            ),
            median_absolute_uncensored_count_delta=(
                "uncensored_count_delta",
                lambda values: values.abs().median(),
            ),
            mean_signed_uncensored_count_delta=("uncensored_count_delta", "mean"),
            uncensored_vlm_fewer_rate=("uncensored_vlm_fewer", "mean"),
            uncensored_vlm_more_rate=("uncensored_vlm_more", "mean"),
            no_box_match_rate=("no_box_matches", "mean"),
            vlm_one_rcnn_multiple_rate=("vlm_one_rcnn_multiple", "mean"),
            mean_iou_including_unmatched=("unmatched_page_iou", "mean"),
            mean_iou_on_pages_with_matches=("matched_page_iou", "mean"),
            mean_vlm_only_entries=("vlm_only_panels", "mean"),
            mean_rcnn_only_panels=("rcnn_only_panels", "mean"),
        )
        .reset_index()
    )
    return summary


def select_review_candidates(data: pd.DataFrame, per_stratum: int) -> pd.DataFrame:
    selected = []
    for (cluster_id, category), group in data.groupby(
        ["cluster_id", "review_category"], sort=True
    ):
        if category == "agreement control":
            group = group.sort_values("avg_match_iou", ascending=False)
        elif category == "same count / low IoU":
            group = group.sort_values("avg_match_iou", ascending=True)
        elif category == "possible VLM cap (>16 raw entries)":
            group = group.sort_values(
                ["raw_vlm_panel_entries", "avg_match_iou"],
                ascending=[False, True],
            )
        else:
            group = group.sort_values(
                ["absolute_embedded_count_delta", "avg_match_iou"],
                ascending=[False, True],
            )
        selected.append(group.head(per_stratum))

    if not selected:
        return data.head(0)

    columns = [
        "sequence_index",
        "canonical_id",
        "cluster_id",
        "review_category",
        "embedded_vlm_panels",
        "rcnn_panels",
        "embedded_count_delta",
        "vlm_panels",
        "raw_vlm_panel_entries",
        "matched_panels",
        "vlm_only_panels",
        "rcnn_only_panels",
        "avg_match_iou",
        "umap_dim1",
        "umap_dim2",
    ]
    return pd.concat(selected, ignore_index=True)[columns]


def make_plots(data: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    plot_summary = summary.copy()
    plot_summary["exact_uncensored_count_match_pct"] = (
        plot_summary["exact_uncensored_count_match_rate"] * 100
    )
    plot_summary["no_box_match_pct"] = plot_summary["no_box_match_rate"] * 100
    metrics = [
        (
            "exact_uncensored_count_match_pct",
            "Exact count agreement on uncensored pages (%)",
            100,
        ),
        (
            "median_absolute_uncensored_count_delta",
            "Median absolute count difference (uncensored pages)",
            1,
        ),
        ("no_box_match_pct", "No matched boxes (%)", 100),
    ]
    for ax, (column, title, scale) in zip(axes, metrics):
        sns.barplot(
            data=plot_summary,
            x="cluster_id",
            y=column,
            color="#4c78a8",
            ax=ax,
            ci=None,
        )
        ax.set_title(title)
        ax.set_xlabel("Embedding cluster")
        ax.set_ylabel("Percent" if scale == 100 else "Panel difference")
        if scale == 100:
            ax.set_ylim(0, 100)
            ax.set_yticks(np.arange(0, 101, 20))
    fig.suptitle("Panel disagreement by existing Stage 3 embedding cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_disagreement_overview.png", dpi=180)
    plt.close(fig)

    delta_order = ["<= -7"] + [f"{value:+d}" for value in range(-6, 0)] + ["0"]
    delta_order += [f"{value:+d}" for value in range(1, 7)] + [">= +7"]
    data = data.copy()
    data["delta_bucket"] = data["uncensored_count_delta"].map(delta_bucket)
    data.loc[
        data["raw_entries_over_embedding_cap"], "delta_bucket"
    ] = "possible cap (>16)"
    distribution = pd.crosstab(
        data["cluster_id"], data["delta_bucket"], normalize="index"
    ).reindex(
        columns=delta_order + ["possible cap (>16)", "unavailable"],
        fill_value=0,
    )
    distribution.to_csv(output_dir / "cluster_delta_distribution.csv")

    fig, ax = plt.subplots(figsize=(16, 7))
    sns.heatmap(
        distribution * 100,
        cmap="mako",
        linewidths=0.15,
        cbar_kws={"label": "Pages in cluster (%)"},
        ax=ax,
    )
    ax.set_title(
        "VLM - R-CNN count differences by cluster "
        "(possible >16-panel cap shown separately)"
    )
    ax.set_xlabel("Signed panel-count difference")
    ax.set_ylabel("Embedding cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_delta_heatmap.png", dpi=180)
    plt.close(fig)

    plot_data = data[data["uncensored_count_delta"].notna()]
    if plot_data.empty:
        raise ValueError("No pages are available for an uncensored count comparison.")
    sample = plot_data.sample(n=min(len(plot_data), 100_000), random_state=42)
    max_delta = max(
        1,
        abs(float(plot_data["uncensored_count_delta"].min())),
        abs(float(plot_data["uncensored_count_delta"].max())),
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        sample["umap_dim1"],
        sample["umap_dim2"],
        c=sample["uncensored_count_delta"],
        cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-max_delta, vcenter=0, vmax=max_delta),
        s=2,
        alpha=0.45,
        rasterized=True,
    )
    fig.colorbar(scatter, ax=ax, label="Uncensored VLM - R-CNN panels")
    ax.set_title("Existing Stage 3 embedding map colored by panel-count difference")
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    fig.tight_layout()
    fig.savefig(output_dir / "umap_panel_count_difference.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze panel-count disagreements across existing embedding clusters."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV summaries, review candidates, and plots.",
    )
    parser.add_argument(
        "--per-stratum",
        type=int,
        default=5,
        help="Maximum review pages per cluster and review category.",
    )
    args = parser.parse_args()
    if args.per_stratum < 1:
        parser.error("--per-stratum must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, unclustered = load_joined_data()
    if data.empty:
        raise ValueError("No alignment records matched the saved embedding clusters.")

    summary = summarize_clusters(data)
    candidates = select_review_candidates(data, args.per_stratum)
    summary.to_csv(args.output_dir / "cluster_disagreement_summary.csv", index=False)
    candidates.to_csv(args.output_dir / "human_review_candidates.csv", index=False)
    if not unclustered.empty:
        unclustered.to_csv(args.output_dir / "pages_without_embedding_cluster.csv", index=False)

    make_plots(data, summary, args.output_dir)

    print(f"Alignment pages: {len(data) + len(unclustered):,}")
    print(f"Pages with saved embedding clusters: {len(data):,}")
    print(f"Pages without a saved embedding cluster: {len(unclustered):,}")
    print(
        "Pages with more than 16 raw VLM entries (possible embedding cap): "
        f"{int(data['raw_entries_over_embedding_cap'].sum()):,}"
    )
    print(f"Human-review candidates: {len(candidates):,}")
    print(
        "Note: embedded_vlm_panels counts valid VLM boxes used by Stage 3 "
        "(up to 16); raw_vlm_panel_entries counts raw alignment entries and "
        "is not a validated full-page panel count."
    )
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
