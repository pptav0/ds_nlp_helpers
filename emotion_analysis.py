# Import shared modules
from nlp_helpers.common_imports import *


def emotion_distribution(
    df: pd.DataFrame,
    group_col: str,                 # e.g. "bucket" or "Reviewer_Nationality"
    emo_col: str = "emo_comb",
    sort_by_group: Optional[str] = None,   # e.g. "All" or "High (≥8)"
    top_k: Optional[int] = None
) -> pd.DataFrame:
    """
    Returns a wide table with <group>_count and <group>_pct columns,
    computed in one pass without creating per-group DataFrame copies.
    """
    # Efficient types (optional but helps big frames)
    if df[emo_col].dtype != "category":
        df = df.copy()
        df[emo_col] = df[emo_col].astype("category")
    if df[group_col].dtype != "category":
        df[group_col] = df[group_col].astype("category")

    # Counts: emotion x group
    cnt = (
        df.groupby([emo_col, group_col], observed=True)
          .size()
          .unstack(group_col, fill_value=0)
    )

    # Percentages per group
    pct = (cnt / cnt.sum(axis=0)).mul(100).round(1)

    # Interleave columns: <group>_count, <group>_pct, ...
    cols = []
    for g in cnt.columns:
        cols += [f"{g}_count", f"{g}_pct"]
    out = pd.concat(
        [cnt.add_suffix("_count"), pct.add_suffix("_pct")],
        axis=1
    )[cols]
    out.index.name = "emotion"

    # Optional sort / head
    if sort_by_group and f"{sort_by_group}_count" in out.columns:
        out = out.sort_values(by=f"{sort_by_group}_count", ascending=False)
    if top_k:
        out = out.head(top_k)

    return out

def plot_emotion_grouped(tbl: pd.DataFrame, top_k: Optional[int] = None, title_suffix=""):
    # infer group labels from *_count columns
    labels = [c[:-6] for c in tbl.columns if c.endswith("_count")]
    if top_k:
        tbl = tbl.head(top_k)

    emotions = tbl.index.tolist()
    idx = np.arange(len(emotions))
    w = 0.8 / max(1, len(labels))  # width split across groups

    fig, axes = plt.subplots(
        nrows=2, ncols=1,
        figsize=(max(8, len(emotions) * 0.6), 10),
        sharex=True
    )

    # --- Counts subplot ---
    ax = axes[0]
    for i, lab in enumerate(labels):
        ax.bar(idx + (i - (len(labels)-1)/2)*w,
               tbl[f"{lab}_count"],
               width=w, label=lab)
    ax.set_ylabel("Count")
    ax.set_title(f"Emotion distribution — Counts {title_suffix}")
    ax.legend()

    # --- Percentages subplot ---
    ax = axes[1]
    for i, lab in enumerate(labels):
        ax.bar(idx + (i - (len(labels)-1)/2)*w,
               tbl[f"{lab}_pct"],
               width=w, label=lab)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"Emotion distribution — Percentage {title_suffix}")
    ax.set_xticks(idx)
    ax.set_xticklabels(emotions, rotation=45, ha="right")

    plt.tight_layout()

    return fig
