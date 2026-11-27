"""Deterministic financial arithmetic. The LLM never does maths - these functions do."""
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CalcResult:
    name: str
    value: Optional[float]
    unit: str                      # "%", "USD"
    formula: str
    inputs: dict
    steps: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    extras: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.value is not None


def _valid(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _fail(name, unit, formula, inputs, msg):
    return CalcResult(name, None, unit, formula, inputs, warnings=[msg])


def percentage_growth(new, old, label="Value"):
    formula = "(New - Old) / Old x 100"
    inputs = {"new": new, "old": old}
    if not (_valid(new) and _valid(old)):
        return _fail(f"{label} growth", "%", formula, inputs, "Missing input value - cannot compute growth.")
    if old == 0:
        return _fail(f"{label} growth", "%", formula, inputs, "Previous value is zero - growth is undefined.")
    warnings = []
    denom = old
    if old < 0:
        denom = abs(old)
        warnings.append("Previous value is negative; growth computed against its absolute value.")
    value = (new - old) / denom * 100
    steps = [f"({new:,.0f} - {old:,.0f}) / {denom:,.0f} x 100 = {value:.2f}%"]
    return CalcResult(f"{label} growth", value, "%", formula, inputs, steps, warnings)


def profit_margin(numerator, revenue, label="Net profit margin", numerator_name="Net income"):
    formula = f"{numerator_name} / Revenue x 100"
    inputs = {numerator_name.lower(): numerator, "revenue": revenue}
    if not (_valid(numerator) and _valid(revenue)):
        return _fail(label, "%", formula, inputs, "Missing input value - cannot compute margin.")
    if revenue == 0:
        return _fail(label, "%", formula, inputs, "Revenue is zero - margin is undefined.")
    value = numerator / revenue * 100
    steps = [f"{numerator:,.0f} / {revenue:,.0f} x 100 = {value:.2f}%"]
    return CalcResult(label, value, "%", formula, inputs, steps)


def net_profit_margin(net_income, revenue):
    return profit_margin(net_income, revenue, "Net profit margin", "Net income")


def operating_profit_margin(operating_income, revenue):
    return profit_margin(operating_income, revenue, "Operating profit margin", "Operating income")


def yoy_comparison(current, previous, label="Value"):
    """Year-over-year comparison: absolute change + percentage growth."""
    res = percentage_growth(current, previous, label)
    res.name = f"{label} year-over-year change"
    if _valid(current) and _valid(previous):
        res.extras = {"absolute_change": current - previous, "current": current, "previous": previous,
                      "direction": "increase" if current > previous else "decrease" if current < previous else "no change"}
        res.steps.insert(0, f"Absolute change = {current:,.0f} - {previous:,.0f} = {current - previous:,.0f}")
    return res
