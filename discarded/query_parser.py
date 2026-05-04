import json
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM = """You are a query parser for a financial RAG system covering Indian equity earnings calls.

Extract any temporal and company filters from the user's query.

Return ONLY valid JSON in this exact format:
{
  "company": "PRIVI" | "MANORAMA" | "MARKS" | null,
  "quarter": "Q1" | "Q2" | "Q3" | "Q4" | null,
  "year": "2024" | "2025" | "2026" | null
}

Rules:
- company: only set if explicitly mentioned (Privi, Manorama, Marksans). null otherwise.
- quarter: extract from mentions like "Q4", "fourth quarter", "last quarter of FY25" etc.
- year: extract fiscal year. "FY25" = "2025", "FY24" = "2024". Use the END year of the fiscal year.
- If multiple quarters/years mentioned, pick the most specific one the question is ASKING ABOUT (not referencing for comparison).
- If no filter is detectable, return null for that field.

Examples:
"What did management say about margins in Q4 FY25?" -> {"company": null, "quarter": "Q4", "year": "2025"}
"Compare Privi's Q2 and Q3 2026 guidance" -> {"company": "PRIVI", "quarter": null, "year": "2026"}
"What are Marksans headcount costs at the Teva facility?" -> {"company": "MARKS", "quarter": null, "year": null}
"How has management outlook changed over last 3 quarters?" -> {"company": null, "quarter": null, "year": null}
"""

def parse_query_filters(question: str, ui_company: str = None) -> dict: # type: ignore
    """
    Extracts temporal filters from natural language query.
    ui_company: company already selected in UI (takes precedence).
    Returns dict with company, quarter, year (any can be None).
    """
    try:
        response = groq_client.chat.completions.create(
            model="groq/compound",  # fast small model for parsing
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}
            ],
            max_tokens=100,
            temperature=0
        )
        raw = response.choices[0].message.content.strip() # type: ignore
        # Strip markdown fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
    except Exception:
        parsed = {"company": None, "quarter": None, "year": None}

    # UI company selection always takes precedence
    if ui_company:
        parsed["company"] = ui_company.upper() # type: ignore

    return parsed


def build_chroma_filter(company=None, quarter=None, year=None) -> dict | None:
    conditions = []
    if company:
        conditions.append({"company": {"$eq": company.upper()}})
    if quarter:
        conditions.append({"quarter": {"$eq": quarter.upper()}})
    if year:
        conditions.append({"year": {"$eq": str(year)}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


if __name__ == "__main__":
    tests = [
        "Despite gross margins expanding in FY25, EBITDA margins contracted in Q4. Reconcile this.",
        "What did management say about Teva facility headcount in Q3 FY25?",
        "Compare Privi margins across Q2 and Q3 2026",
        "How has management outlook changed over last 3 quarters?",
        "Marksans R&D spend target vs actual in FY24 and FY25"
    ]
    for q in tests:
        result = parse_query_filters(q)
        print(f"Q: {q[:60]}...")
        print(f"   → {result}\n")