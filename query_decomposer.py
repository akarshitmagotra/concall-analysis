import json
import os
import chromadb
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

BASE_SYSTEM = """You are a query decomposer for a financial RAG system covering Indian equity earnings calls.

Your job:
1. Score the query complexity (1-5)
   - 1: Single fact, single time period
   - 2-3: Comparison or trend across 2-3 periods
   - 4-5: Multi-hop, cross-period, requires reconciling conflicting data

2. Break the query into 1-5 atomic sub-queries based on the score.
   - Each sub-query must be answerable from a SINGLE quarter's transcript
   - Each sub-query must have explicit filters where determinable
   - CRITICAL: Only generate sub-queries for quarters listed in AVAILABLE DATA below
   - If a query asks for data outside available quarters, note it — do not generate a sub-query for it

Return ONLY valid JSON, no markdown, no preamble:
{
  "complexity_score": <1-5>,
  "reasoning": "<one line why this score>",
  "sub_queries": [
    {
      "question": "<atomic sub-question>",
      "company": "<PRIVI|MANORAMA|MARKS|null>",
      "quarter": "<Q1|Q2|Q3|Q4|null>",
      "year": "<2024|2025|2026|null>"
    }
  ]
}

Rules:
- null means no filter — retrieve from all matching chunks
- If user selects a company in UI, always set that company on every sub-query
- FY25 = year 2025, FY26 = year 2026, FY24 = year 2024
- Split on time periods first, then on topics
- Never generate more than 5 sub-queries
- Never generate a sub-query for a company/quarter/year not in AVAILABLE DATA"""


def get_available_quarters(collection) -> str:
    """
    Pulls all distinct company/quarter/year combinations from ChromaDB.
    Returns formatted string for injection into decomposer system prompt.
    """
    results = collection.get(include=["metadatas"])
    seen = set()
    for m in results["metadatas"]:
        seen.add(f"{m['company']} {m['quarter']} {m['year']}")
    lines = sorted(seen)
    return "\n".join(lines)


def decompose_query(question: str, available_quarters: str, ui_company: str = None) -> dict: # type: ignore
    """
    Decomposes a user query into scored sub-queries with hard metadata filters.
    available_quarters: string from get_available_quarters()
    ui_company: company selected in UI — forced onto all sub-queries.
    """
    system_prompt = f"{BASE_SYSTEM}\n\nAVAILABLE DATA:\n{available_quarters}"

    user_msg = question
    if ui_company:
        user_msg = f"[User has selected company: {ui_company.upper()}]\n{question}"

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant", # more powerful model for complex reasoning
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg}
            ],
            max_tokens=600,
            temperature=0
        )
        raw = response.choices[0].message.content.strip() # type: ignore
        raw = raw.replace("```json", "").replace("```", "").strip()
        print(f"RAW RESPONSE: '{raw}'")
        result = json.loads(raw)

        # Force UI company on all sub-queries if set
        if ui_company:
            for sq in result.get("sub_queries", []):
                sq["company"] = ui_company.upper()

        return result

    except Exception as e:
        return {
            "complexity_score": 1,
            "reasoning": f"Parse failed: {e}",
            "sub_queries": [
                {
                    "question": question,
                    "company": ui_company.upper() if ui_company else None,
                    "quarter": None,
                    "year": None
                }
            ]
        }


def build_chroma_filter(company=None, quarter=None, year=None):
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
    # Test with real ChromaDB data
    client     = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("concalls")
    available  = get_available_quarters(collection)
    

    print("Available quarters in DB:")
    print(available)
    print()

    tests = [
        ("What was Marksans EBITDA margin in Q2 FY26?", "MARKS"),
        ("Despite gross margins expanding in FY25, EBITDA contracted in Q4. Reconcile using Teva headcount and freight costs.", "MARKS"),
        ("Compare Privi Q2 and Q3 2026 margin guidance vs delivery.", "PRIVI"),
        ("How has management outlook changed over last 3 quarters?", None),
        ("What is Manorama's working capital cycle and how has inventory changed in FY25 vs FY26?", "MANORAMA"),
    ]

    for q, company in tests:
        result = decompose_query(q, available_quarters=available, ui_company=company)
        print(f"Q: {q[:70]}...")
        print(f"Score: {result['complexity_score']} — {result['reasoning']}")
        for i, sq in enumerate(result["sub_queries"], 1):
            print(f"  {i}. [{sq['company']} {sq['quarter']} {sq['year']}] {sq['question']}")
        print()