def fmt_usd(v):
    """Human friendly USD formatting."""
    if v is None:
        return "n/a"
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f} billion"
    if a >= 1e6:
        return f"${v / 1e6:,.2f} million"
    return f"${v:,.0f}"


def fmt_pct(v, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.2f}%" if signed else f"{v:.2f}%"
