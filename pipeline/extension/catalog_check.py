"""Check computed CSVs across numerical platforms without rounding identifiers."""
import csv
from math import isclose
import re


def equivalent(actual, reference):
    """Compare all cells in order. Permit tiny rounding differences in decimal fields."""
    with actual.open(newline="") as left, reference.open(newline="") as right:
        rows = zip(csv.reader(left), csv.reader(right), strict=True)
        keys, expected = next(rows)
        if keys != expected:
            raise ValueError(f"Changed columns in {actual.name}")
        for line, (observed, saved) in enumerate(rows, 2):
            for field, a, b in zip(keys, observed, saved, strict=True):
                if a == b:
                    continue
                # Only floating-point fields may differ. Never cast IDs to floats.
                decimal = r"[+-]?(?:\d+\.\d+|\d+(?:\.\d+)?[eE][+-]?\d+)"
                if (not field.lower().endswith("id") and re.fullmatch(decimal, a)
                        and re.fullmatch(decimal, b)
                        and isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8)):
                    continue
                raise ValueError(f"{actual.name}:{line} {field}: got {a!r}, expected {b!r}")
