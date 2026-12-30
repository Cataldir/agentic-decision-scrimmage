"""The synthetic H3 case outcomes displayed in the scrimmage.

H/L indicate the context; uppercase means the risky potential outcome is 2.
This fixture is external scoring data, never an input to the forecaster.
"""

CASES = (
    "lHllHlHHlhLllLHhllHHhlLHhHlHlHlHHLHHHHlHLhHhHHLlhlLlllHllHlHHlHL"
    "lhlllHlHlHHhhlHHLlHllhHHLhhlHlHlllHHlHlLlHllHllhlllHHHlLHlHlHHHH"
    "llHHllLHHlllhhHlHllHlHlhHlHHHLLlHLlHHLlLHHLLllLHhHllHlhLlHHHlHHH"
    "llllHlHllllHHHHHlHHHHllhllHHHlHlHHlHlHhHHHllLlllHlHHHHHlHHHHhllH"
)


def cases():
    return [
        {"context": "high" if c.upper() == "H" else "low",
         "risky_success": c.isupper()}
        for c in CASES
    ]
