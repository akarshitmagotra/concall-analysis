import re

# Keyword patterns per section type
SECTION_PATTERNS = {
    "financial_summary": [
        r"revenue", r"ebitda", r"margin", r"profit", r"sales", r"earnings",
        r"gross margin", r"operating profit", r"net profit", r"income",
        r"quarter.*results", r"financial.*performance"
    ],
    "guidance": [
        r"guidance", r"outlook", r"expect", r"target", r"forecast",
        r"next quarter", r"going forward", r"aim", r"plan to", r"anticipate",
        r"FY2[0-9]", r"by.*2026", r"by.*2027", r"by.*2028"
    ],
    "investment_capex": [
        r"capex", r"capital expenditure", r"investment", r"expansion",
        r"capacity", r"plant", r"facility", r"crore.*invest", r"CWIP",
        r"5k.*1k", r"new.*plant", r"phase [0-9]"
    ],
    "risks": [
        r"risk", r"headwind", r"challenge", r"concern", r"pressure",
        r"competition", r"regulatory", r"raw material.*cost", r"inflation",
        r"geopolit", r"currency.*risk", r"forex.*loss"
    ],
    "opportunities": [
        r"opportunit", r"growth.*driver", r"market.*share", r"new.*market",
        r"new.*product", r"launch", r"pipeline", r"diversif"
    ],
    "opening_remarks": [
        r"welcome", r"good (morning|afternoon|evening)", r"thank.*joining",
        r"pleased to.*report", r"highlights.*quarter", r"opening"
    ],
    "qa": [
        r"question.*answer", r"analyst.*question", r"moderator",
        r"next question", r"participant", r"operator"
    ]
}

# Compile patterns
COMPILED = {
    section: [re.compile(p, re.IGNORECASE) for p in patterns]
    for section, patterns in SECTION_PATTERNS.items()
}


def detect_section_type(chunk_text: str) -> str:
    """
    Returns the most likely section type for a chunk.
    Scores each section by keyword matches, returns highest scoring.
    Defaults to 'general' if no strong signal.
    """
    scores = {section: 0 for section in COMPILED}

    for section, patterns in COMPILED.items():
        for pattern in patterns:
            if pattern.search(chunk_text):
                scores[section] += 1

    best_section = max(scores, key=scores.get)
    best_score   = scores[best_section]

    return best_section if best_score >= 2 else "general"


def has_numbers(text: str) -> bool:
    """True if chunk contains 3+ numeric values (integers or decimals)."""
    numbers = re.findall(r'\b\d+\.?\d*\b', text)
    return len(numbers) >= 3


if __name__ == "__main__":
    tests = [
        "Revenue for Q2 2026 was ₹532 crores, up 22% YoY. EBITDA margin improved to 24.8% from 22.3% in the prior quarter.",
        "We expect to complete the expansion by March 2026, targeting ₹5000 crores revenue by FY29.",
        "Raw material costs remain a key risk. CST prices have been volatile and any spike could compress margins.",
        "Good morning everyone and welcome to the Q2 FY26 earnings call of Privi Speciality Chemicals.",
        "Next question is from Rahul Sharma from ICICI Securities. Please go ahead.",
    ]
    for t in tests:
        print(f"Section: {detect_section_type(t):<20} Numbers: {has_numbers(t)} | {t[:60]}...")