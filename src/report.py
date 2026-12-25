"""Small markdown helpers for report files."""
import numpy as np


def md_table(df, index=True, floatfmt=".3g"):
    """Minimal markdown table renderer (avoids an extra 'tabulate' dependency)."""
    df = df.reset_index() if index else df

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt) if np.isfinite(v) else "NaN"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])
