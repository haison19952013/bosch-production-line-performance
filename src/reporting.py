"""Small helpers for writing markdown reports."""

import pandas as pd


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    rows = [list(df.columns), ["---"] * len(df.columns)]
    rows += [[str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)
