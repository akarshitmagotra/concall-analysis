"""
Company data acquisition CLI — fetches concall transcripts (BSE), annual report
links (BSE + IR page), and financials (Screener.in) into the folder/naming
conventions the ingestion pipeline expects. Acquisition only; does not touch
app.py, ingestion.py, or chroma_db.

Usage:
    python fetch_company.py MARKS --concalls 4 --annual 3 --financials
"""

import argparse
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin

import pdfplumber
import requests
from dotenv import load_dotenv

load_dotenv()

# ---- Paths -----------------------------------------------------------------

ROOT_DIR = Path(__file__).parent
COMPANIES_FILE = ROOT_DIR / "companies.json"
CONCALLS_DIR = ROOT_DIR / "concalls"
FIN_DIR = ROOT_DIR / "fin"
SCREENER_STATE_FILE = ROOT_DIR / ".screener_session.json"

# ---- BSE ---------------------------------------------------------------

BSE_BASE_URL = "https://www.bseindia.com/"
BSE_API_URL = "https://api.bseindia.com/BseIndiaAPI/api"

# Headers matched against the actively-maintained `bse` PyPI package (v3.3.0),
# which reverse-engineers what bseindia.com's own frontend sends. Requests
# without a browser UA + Origin/Referer get a 403.
BSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Origin": BSE_BASE_URL,
    "Referer": BSE_BASE_URL,
    "Connection": "keep-alive",
}

REQUEST_TIMEOUT = 15
RATE_LIMIT_SECONDS = 1.5
CONCALL_LOOKBACK_YEARS = 3
DEFAULT_CONCALLS = 4
DEFAULT_ANNUAL = 3

TRANSCRIPT_KEYWORDS = [
    "transcript", "concall", "con call", "conference call",
    "earnings call", "analyst call",
]
ANNUAL_REPORT_KEYWORDS = ["annual report"]


# ---- Fiscal quarter derivation ---------------------------------------------
#
# Indian FY: Q1=Apr-Jun, Q2=Jul-Sep, Q3=Oct-Dec, Q4=Jan-Mar. The YEAR is the
# calendar year the FY *ends* in. A concall is held a few weeks *after* the
# quarter it discusses closes, so "which quarter is this call about" is the
# most-recently-CLOSED quarter as of the announcement date, not the calendar
# quarter the announcement date itself falls in.
#
# Verified against 5 independent real filenames (rename.py's existing map,
# plus Marksans' own site and third-party earnings-call trackers):
#   Jan 2025 announcement -> Q3 FY2025   May 2025 -> Q4 FY2025
#   Nov 2025 -> Q2 FY2026   Jan 2026 -> Q3 FY2026   May 2026 -> Q4 FY2026

def calendar_month_to_fy_bucket(month: int, year: int):
    """FY quarter whose date range CONTAINS this calendar month."""
    if month in (4, 5, 6):
        return 1, year + 1
    elif month in (7, 8, 9):
        return 2, year + 1
    elif month in (10, 11, 12):
        return 3, year + 1
    else:
        return 4, year


def infer_quarter_from_announcement_date(dt: datetime):
    """Which quarter a concall held on `dt` most likely discusses."""
    q, fy = calendar_month_to_fy_bucket(dt.month, dt.year)
    if q == 1:
        return 4, fy - 1
    return q - 1, fy


MONTH_NAME_TO_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _normalize_fy(raw) -> int:
    n = int(raw)
    return 2000 + n if n < 100 else n


def quarter_fy_from_period_end(month_name: str, year: int):
    """'quarter ended <month> <year>' -> that date's own FY bucket (no offset;
    the period-end date is itself inside the quarter being reported)."""
    month = MONTH_NAME_TO_NUM.get(month_name.strip(".").lower())
    if not month:
        return None
    return calendar_month_to_fy_bucket(month, year)


QFY_RE = re.compile(r"\bQ\s?([1-4])\s*[-–,]?\s*(?:FY|F\.?\s?Y\.?)\s*'?\s*(\d{2,4})\b", re.IGNORECASE)
FYQ_RE = re.compile(r"\b(?:FY|F\.?\s?Y\.?)\s*'?\s*(\d{2,4})\s*[-–,]?\s*Q\s?([1-4])\b", re.IGNORECASE)
PERIOD_END_RE = re.compile(
    r"quarter\s+end(?:ed|ing)\s+(?:on\s+)?([A-Za-z]+)\.?\s+\d{1,2}\s*,?\s+(\d{4})", re.IGNORECASE
)


def extract_quarter_fy_from_pdf(pdf_bytes: bytes):
    """Best-confidence (quarter, fy) from the transcript's own title/first
    pages, or (None, reason) if it can't be pinned down unambiguously. Only
    the first 2 pages are scanned deliberately — transcript bodies routinely
    mention several quarters in YoY/QoQ comparisons, which would make a
    whole-document scan ambiguous almost every time."""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text = "\n".join((pg.extract_text() or "") for pg in pdf.pages[:2])
    except Exception as e:
        return None, f"PDF text extraction failed ({e})"

    if not text.strip():
        return None, "no extractable text on first 2 pages (scanned/image PDF?)"

    candidates = set()
    for m in QFY_RE.finditer(text):
        candidates.add((int(m.group(1)), _normalize_fy(m.group(2))))
    for m in FYQ_RE.finditer(text):
        candidates.add((int(m.group(2)), _normalize_fy(m.group(1))))
    for m in PERIOD_END_RE.finditer(text):
        result = quarter_fy_from_period_end(m.group(1), int(m.group(2)))
        if result:
            candidates.add(result)

    if len(candidates) == 1:
        return candidates.pop(), None
    if not candidates:
        return None, "no quarter/FY pattern matched in PDF text"
    return None, f"ambiguous — multiple candidates found {sorted(candidates)}"


YEAR_RANGE_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b")
FY_RE = re.compile(r"\bFY\s*'?\s*(\d{2,4})\b", re.IGNORECASE)


def extract_year_label(text: str):
    """Best-effort FY label from an annual report's headline text, e.g.
    'Annual Report 2025-26' -> 'FY2026'. Returns None rather than guessing."""
    m = YEAR_RANGE_RE.search(text)
    if m:
        start, end_raw = int(m.group(1)), m.group(2)
        end = int(end_raw) if len(end_raw) == 4 else (start // 100) * 100 + int(end_raw)
        return f"FY{end}"
    m = FY_RE.search(text)
    if m:
        return f"FY{_normalize_fy(m.group(1))}"
    return None


# ---- BSE announcement fetching ---------------------------------------------

def _matches_any_keyword(text: str, keywords) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


def fetch_bse_announcements(session, scripcode, from_date, to_date, max_pages=20):
    """All corporate announcement rows for a scrip in a date range, paginated.
    strCat/subcategory are left as '-1' (all) deliberately: BSE's category
    tagging is inconsistent in practice (samples show CATEGORYNAME null on
    filings that clearly belong to a category), so callers keyword-match the
    headline text themselves instead of trusting a category filter."""
    rows = []
    page = 1
    total = None
    error = None

    while page <= max_pages:
        time.sleep(RATE_LIMIT_SECONDS)
        try:
            resp = session.get(
                f"{BSE_API_URL}/AnnSubCategoryGetData/w",
                params={
                    "pageno": page,
                    "strCat": "-1",
                    "subcategory": "-1",
                    "strPrevDate": from_date.strftime("%Y%m%d"),
                    "strToDate": to_date.strftime("%Y%m%d"),
                    "strSearch": "P",
                    "strscrip": scripcode,
                    "strType": "C",
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            error = f"BSE announcements request failed on page {page}: {e}"
            break

        table = data.get("Table") or []
        if not table:
            break
        rows.extend(table)

        if total is None:
            table1 = data.get("Table1") or []
            if table1 and table1[0].get("ROWCNT"):
                total = table1[0]["ROWCNT"]

        if total is not None and len(rows) >= total:
            break
        page += 1

    return rows, error


def _row_date(row):
    raw = row.get("NEWS_DT") or row.get("DissemDT")
    try:
        return datetime.fromisoformat(raw)
    except Exception:
        return None


def _attachment_url_candidates(attachment_name):
    return [f"{BSE_BASE_URL}xml-data/corpfiling/{variant}/{attachment_name}" for variant in ("AttachLive", "AttachHis")]


def download_bse_attachment(session, attachment_name):
    """Fetch a filing's PDF bytes. BSE serves recent filings from AttachLive/
    and older ones from AttachHis/ — no live way to know which without
    trying, so attempt both and validate via the %PDF magic bytes (a 404
    sometimes still returns HTTP 200 with an HTML error page)."""
    last_error = None
    for url in _attachment_url_candidates(attachment_name):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                return resp.content, url, None
            last_error = f"{url.rsplit('/', 2)[-2]}: HTTP {resp.status_code}"
        except requests.RequestException as e:
            last_error = f"{url.rsplit('/', 2)[-2]}: {e}"
    return None, None, last_error or "unknown error"


def verify_bse_link(session, attachment_name):
    """Confirm a working download URL WITHOUT pulling the (200+ page) body —
    used for annual-report links, which are print-only in this prototype."""
    for url in _attachment_url_candidates(attachment_name):
        try:
            resp = session.head(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            if resp.status_code == 200:
                return url
            if resp.status_code == 405:  # static host may not support HEAD
                with session.get(url, timeout=REQUEST_TIMEOUT, stream=True) as r:
                    if r.status_code == 200:
                        return url
        except requests.RequestException:
            continue
    return None


# ---- Sub-task 1: concall transcripts ---------------------------------------

def fetch_concalls(company_code, company_info, limit):
    CONCALLS_DIR.mkdir(exist_ok=True)
    outcome = {"fetched": [], "skipped": [], "needs_review": [], "failed": []}

    session = requests.Session()
    session.headers.update(BSE_HEADERS)

    to_date = datetime.now()
    from_date = to_date - timedelta(days=CONCALL_LOOKBACK_YEARS * 365)

    rows, error = fetch_bse_announcements(session, company_info["bse_scrip"], from_date, to_date)
    if error:
        print(f"  Warning: {error}")
        outcome["failed"].append({"item": "BSE announcement listing", "reason": error})

    dated = [(r, _row_date(r)) for r in rows]
    matches = [
        (r, d) for r, d in dated
        if d is not None and _matches_any_keyword(f"{r.get('NEWSSUB', '')} {r.get('HEADLINE') or ''}", TRANSCRIPT_KEYWORDS)
    ]
    matches.sort(key=lambda pair: pair[1], reverse=True)

    if not matches:
        print(f"  No transcript-tagged BSE filings found in the last {CONCALL_LOOKBACK_YEARS} years.")
        return outcome

    for row, ann_date in matches[:limit]:
        headline = row.get("NEWSSUB") or row.get("HEADLINE") or "(no headline)"
        item_label = f"{headline[:70]} ({ann_date.date()})"
        attachment = row.get("ATTACHMENTNAME")

        if not attachment:
            print(f"  FAILED   {item_label} — no PDF attachment on this filing")
            outcome["failed"].append({"item": item_label, "reason": "no PDF attachment"})
            continue

        date_q, date_fy = infer_quarter_from_announcement_date(ann_date)

        time.sleep(RATE_LIMIT_SECONDS)
        pdf_bytes, source_url, dl_error = download_bse_attachment(session, attachment)
        if pdf_bytes is None:
            print(f"  FAILED   {item_label} — download failed ({dl_error})")
            outcome["failed"].append({"item": item_label, "reason": f"download failed: {dl_error}"})
            continue

        pdf_guess, pdf_note = extract_quarter_fy_from_pdf(pdf_bytes)

        if pdf_guess is not None and pdf_guess == (date_q, date_fy):
            q, fy, confident, note = pdf_guess[0], pdf_guess[1], True, None
        elif pdf_guess is not None:
            q, fy, confident = pdf_guess[0], pdf_guess[1], False
            note = (f"PDF text says Q{pdf_guess[0]} FY{pdf_guess[1]}, but the announcement date "
                    f"({ann_date.date()}) implies Q{date_q} FY{date_fy}. Used the PDF value — verify.")
        else:
            q, fy, confident = date_q, date_fy, False
            note = (f"Could not confirm quarter/FY from PDF text ({pdf_note}). "
                    f"Used announcement-date estimate Q{q} FY{fy} — verify.")

        fname = f"{company_code}_Q{q}_{fy}.pdf" if confident else f"{company_code}_Q{q}_{fy}_NEEDSREVIEW.pdf"
        target = CONCALLS_DIR / fname

        if target.exists():
            print(f"  SKIP     {fname} — already exists")
            outcome["skipped"].append({"item": fname, "reason": "already exists"})
            continue

        target.write_bytes(pdf_bytes)
        if confident:
            print(f"  FETCHED  {fname}")
            outcome["fetched"].append({"item": fname, "source": source_url})
        else:
            print(f"  WARNING  {fname} — {note}")
            outcome["needs_review"].append({"item": fname, "reason": note})

    return outcome


# ---- Sub-task 2: annual report links ---------------------------------------

def scrape_ir_annual_reports(ir_url, limit):
    """Best-effort regex scrape of a company's investor-relations page for
    annual-report PDF links. Every company runs a differently-built site with
    no shared structure to rely on, so this degrades to 'browse it yourself'
    on any failure rather than pretending to have found nothing relevant."""
    headers = {
        "User-Agent": BSE_HEADERS["User-Agent"],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    try:
        resp = requests.get(ir_url, headers=headers, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        html = resp.text
    except Exception as e:
        return [], f"could not fetch IR page ({e})"

    found = []
    for m in re.finditer(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL):
        href, raw_text = m.group(1), m.group(2)
        if ".pdf" not in href.lower():
            continue
        link_text = re.sub(r"<[^>]+>", " ", raw_text).strip()
        if "annual" not in f"{href} {link_text}".lower():
            continue
        found.append((link_text or href.rsplit("/", 1)[-1], urljoin(ir_url, href)))

    seen, deduped = set(), []
    for label, url in found:
        if url not in seen:
            seen.add(url)
            deduped.append((label, url))

    if not deduped:
        return [], "page fetched OK but no annual-report PDF links matched"
    return deduped[:limit], None


def find_annual_report_links(company_code, company_info, limit):
    """Links only — does not download. These are 200+ page PDFs; the user
    picks which years they actually want."""
    result = {"bse": [], "ir": [], "bse_error": None, "ir_error": None}

    session = requests.Session()
    session.headers.update(BSE_HEADERS)

    to_date = datetime.now()
    from_date = to_date - timedelta(days=(limit + 2) * 365)
    rows, error = fetch_bse_announcements(session, company_info["bse_scrip"], from_date, to_date)
    if error:
        print(f"  BSE warning: {error}")
        result["bse_error"] = error

    dated = [(r, _row_date(r)) for r in rows]
    matches = [
        (r, d) for r, d in dated
        if d is not None and _matches_any_keyword(f"{r.get('NEWSSUB', '')} {r.get('HEADLINE') or ''}", ANNUAL_REPORT_KEYWORDS)
    ]
    matches.sort(key=lambda pair: pair[1], reverse=True)

    if not matches:
        print("  [BSE] No annual-report-tagged filings found in the lookback window.")
    for row, ann_date in matches[:limit]:
        headline = row.get("NEWSSUB") or row.get("HEADLINE") or "(no headline)"
        attachment = row.get("ATTACHMENTNAME")
        label = extract_year_label(headline) or "year unclear from headline"

        if not attachment:
            print(f"  [BSE] ({label}) {headline} — no PDF attachment on this filing")
            continue

        time.sleep(RATE_LIMIT_SECONDS)
        url = verify_bse_link(session, attachment)
        if url:
            print(f"  [BSE] ({label}) {headline} — filed {ann_date.date()}\n        {url}")
            result["bse"].append({"headline": headline, "date": str(ann_date.date()), "url": url, "year_label": label})
        else:
            print(f"  [BSE] ({label}) {headline} — filed {ann_date.date()} — WARNING: link could not be verified (tried AttachLive/AttachHis)")
            result["bse_error"] = result["bse_error"] or "one or more attachments could not be verified live"

    print()
    ir_url = company_info.get("ir_annual_reports_url")
    if not ir_url:
        print("  [IR] No investor-relations URL on file for this company.")
        return result

    ir_links, ir_err = scrape_ir_annual_reports(ir_url, limit)
    if ir_err:
        print(f"  [IR] Could not auto-extract links ({ir_err}). Browse manually: {ir_url}")
        result["ir_error"] = ir_err
    else:
        for label, url in ir_links:
            print(f"  [IR] {label} — {url}")
        result["ir"] = [{"label": label, "url": url} for label, url in ir_links]

    return result


# ---- Sub-task 3: Screener.in financials ------------------------------------

def fetch_financials(company_code, company_info):
    """Playwright, headless: log in once, cache session state, click the
    'Export to Excel' control and capture the resulting download. UNVERIFIED
    against the live site — see summary notes."""
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
    except ImportError:
        return {"ok": False, "reason": "playwright not installed (uv sync should have pulled it in)"}

    email = os.getenv("SCREENER_EMAIL")
    password = os.getenv("SCREENER_PASSWORD")
    if not email or not password:
        return {"ok": False, "reason": "SCREENER_EMAIL / SCREENER_PASSWORD not set in .env"}

    slug = company_info.get("screener_slug") or company_info.get("nse_symbol")
    if not slug:
        return {"ok": False, "reason": "no screener_slug or nse_symbol in companies.json for this company"}

    FIN_DIR.mkdir(exist_ok=True)

    launch_kwargs = {"headless": True}
    sandbox_chromium = "/opt/pw-browsers/chromium"
    if os.path.exists(sandbox_chromium):
        # Pinned browser revision in this sandbox doesn't match the installed
        # playwright package; irrelevant on a normal machine with a plain
        # `playwright install chromium`, so only applied when the path exists.
        launch_kwargs["executable_path"] = sandbox_chromium

    def is_logged_in(page):
        try:
            return page.locator('a[href*="/login/"]').count() == 0
        except Exception:
            return False

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            context_kwargs = {"accept_downloads": True}
            if SCREENER_STATE_FILE.exists():
                context_kwargs["storage_state"] = str(SCREENER_STATE_FILE)
            context = browser.new_context(**context_kwargs)
            page = context.new_page()

            def do_login():
                page.goto("https://www.screener.in/login/", timeout=30000)
                page.fill('input[name="username"]', email)
                page.fill('input[name="password"]', password)
                page.click('button[type="submit"]')
                page.wait_for_load_state("networkidle", timeout=30000)

            if not SCREENER_STATE_FILE.exists():
                do_login()
                if not is_logged_in(page):
                    browser.close()
                    return {"ok": False, "reason": "login failed — check credentials (or Screener may be showing a captcha headless automation can't solve)"}
                context.storage_state(path=str(SCREENER_STATE_FILE))

            company_url = f"https://www.screener.in/company/{slug}/consolidated/"
            page.goto(company_url, timeout=30000)

            if not is_logged_in(page):
                # cached session expired — retry once
                do_login()
                if not is_logged_in(page):
                    browser.close()
                    return {"ok": False, "reason": "cached session expired and re-login failed — check credentials"}
                context.storage_state(path=str(SCREENER_STATE_FILE))
                page.goto(company_url, timeout=30000)

            if page.locator("text=Page not found").count() > 0:
                company_url = f"https://www.screener.in/company/{slug}/"
                page.goto(company_url, timeout=30000)

            export_button = page.locator('button[formaction*="/user/company/export/"]').first
            if export_button.count() == 0:
                export_button = page.locator('a[href*="/user/company/export/"]').first
            if export_button.count() == 0:
                export_button = page.get_by_text("Export to Excel").first
            if export_button.count() == 0:
                browser.close()
                return {"ok": False, "reason": f"export control not found on {company_url} — Screener's page layout may not match what this was written against"}

            try:
                with page.expect_download(timeout=30000) as download_info:
                    export_button.click()
                download = download_info.value
            except PlaywrightTimeoutError:
                browser.close()
                return {"ok": False, "reason": "clicked export but no download started within 30s"}

            target_path = FIN_DIR / f"{company_code}.xlsx"
            download.save_as(str(target_path))
            browser.close()
            return {"ok": True, "path": str(target_path)}
    except Exception as e:
        return {"ok": False, "reason": f"unexpected error: {e}"}


# ---- CLI ---------------------------------------------------------------

def load_companies():
    with open(COMPANIES_FILE) as f:
        return json.load(f)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Fetch source documents for a company into the folder/naming conventions this repo's ingestion pipeline expects.",
        epilog="Company must be a key in companies.json. --financials needs SCREENER_EMAIL/SCREENER_PASSWORD in .env.",
    )
    parser.add_argument("company", type=str, help="Internal ticker from companies.json, e.g. MARKS")
    parser.add_argument(
        "--concalls", type=int, nargs="?", const=DEFAULT_CONCALLS, default=None, metavar="N",
        help=f"Download the N most recent concall transcripts from BSE (default {DEFAULT_CONCALLS})",
    )
    parser.add_argument(
        "--annual", type=int, nargs="?", const=DEFAULT_ANNUAL, default=None, metavar="N",
        help=f"Print links to the N most recent annual reports — BSE + IR page, not downloaded (default {DEFAULT_ANNUAL})",
    )
    parser.add_argument(
        "--financials", action="store_true",
        help="Fetch the latest financials Excel export from Screener.in via Playwright",
    )
    return parser


def print_final_summary(summary):
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if "concalls" in summary:
        c = summary["concalls"]
        print(f"\nConcalls: {len(c['fetched'])} fetched, {len(c['skipped'])} skipped, "
              f"{len(c['needs_review'])} flagged for review, {len(c['failed'])} failed")
        for f in c["fetched"]:
            print(f"  fetched       {f['item']}")
        for s in c["skipped"]:
            print(f"  skipped       {s['item']} ({s['reason']})")
        for n in c["needs_review"]:
            print(f"  needs review  {n['item']} — {n['reason']}")
        for f in c["failed"]:
            print(f"  failed        {f['item']} — {f['reason']}")

    if "annual" in summary:
        a = summary["annual"]
        print(f"\nAnnual report links: {len(a.get('bse', []))} from BSE, {len(a.get('ir', []))} from IR page (links only)")
        if a.get("bse_error"):
            print(f"  BSE note: {a['bse_error']}")
        if a.get("ir_error"):
            print(f"  IR note: {a['ir_error']}")

    if "financials" in summary:
        fdata = summary["financials"]
        if fdata.get("ok"):
            print(f"\nFinancials: saved to {fdata['path']}")
        else:
            print(f"\nFinancials: FAILED — {fdata.get('reason')}")

    print()


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        companies = load_companies()
    except Exception as e:
        print(f"Error loading {COMPANIES_FILE.name}: {e}")
        sys.exit(1)

    company_code = args.company.upper()
    if company_code not in companies:
        print(f"Error: '{company_code}' is not in {COMPANIES_FILE.name}.")
        print(f"Known companies: {', '.join(sorted(companies))}")
        sys.exit(1)
    company_info = companies[company_code]

    if args.concalls is None and args.annual is None and not args.financials:
        parser.print_help()
        print("\nNothing requested — pass --concalls N, --annual N, and/or --financials.")
        sys.exit(0)

    print(f"=== {company_code} — {company_info['name']} ===")
    summary = {}

    if args.concalls is not None:
        print(f"\n--- Concall transcripts (BSE scrip {company_info['bse_scrip']}, up to {args.concalls}) ---")
        try:
            summary["concalls"] = fetch_concalls(company_code, company_info, args.concalls)
        except Exception as e:
            print(f"  Unexpected error in concall fetch: {e}")
            summary["concalls"] = {"fetched": [], "skipped": [], "needs_review": [], "failed": [{"item": "concalls", "reason": str(e)}]}

    if args.annual is not None:
        print(f"\n--- Annual report links (up to {args.annual}) ---")
        try:
            summary["annual"] = find_annual_report_links(company_code, company_info, args.annual)
        except Exception as e:
            print(f"  Unexpected error finding annual report links: {e}")
            summary["annual"] = {"bse": [], "ir": [], "bse_error": str(e), "ir_error": None}

    if args.financials:
        print("\n--- Financials (Screener.in via Playwright) ---")
        try:
            summary["financials"] = fetch_financials(company_code, company_info)
        except Exception as e:
            print(f"  Unexpected error fetching financials: {e}")
            summary["financials"] = {"ok": False, "reason": str(e)}

    print()
    print_final_summary(summary)


if __name__ == "__main__":
    main()
