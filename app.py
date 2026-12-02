import hashlib
import html as html_lib
import io
import os
import re
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pdfplumber
import pymupdf
import pytesseract
from PIL import Image
import streamlit as st

# Ollama is optional at import time. If unavailable, the app can still use
# its existing deterministic extraction pipeline and clearly report the fallback.
try:
    from ai_extractor import extract_invoice_with_ai
    AI_IMPORT_ERROR = None
except Exception as ai_import_error:
    extract_invoice_with_ai = None
    AI_IMPORT_ERROR = str(ai_import_error)


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
PO_FILE = PROJECT_DIR / "po_dataset.csv"
DB_PATH = PROJECT_DIR / "invoice_history.db"


def configure_tesseract():
    """Locate Tesseract on Windows or Linux (including Streamlit Cloud)."""
    discovered = shutil.which("tesseract")

    if discovered:
        pytesseract.pytesseract.tesseract_cmd = discovered
        return discovered

    # Common Windows installation path used for local development.
    windows_candidate = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_candidate.exists():
        pytesseract.pytesseract.tesseract_cmd = str(windows_candidate)
        os.environ["PATH"] = (
            str(windows_candidate.parent)
            + os.pathsep
            + os.environ.get("PATH", "")
        )
        return str(windows_candidate)

    return None


TESSERACT_EXE = configure_tesseract()


# ============================================================
# 2. DATABASE
# ============================================================

def init_database():
    """Create and safely upgrade the invoice history database."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invoice_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vendor_id TEXT,
                invoice_number TEXT,
                po_number TEXT,
                invoice_total REAL,
                decision TEXT,
                reason TEXT,
                created_at TEXT,
                vendor_name TEXT,
                invoice_date TEXT,
                subtotal REAL,
                gst REAL,
                invoice_fingerprint TEXT,
                source_history_id INTEGER,
                currency TEXT
            )
            """
        )

        # Safely add columns when opening a database created by an older app version.
        existing_columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(invoice_history)").fetchall()
        }
        new_columns = {
            "vendor_name": "TEXT",
            "invoice_date": "TEXT",
            "subtotal": "REAL",
            "gst": "REAL",
            "invoice_fingerprint": "TEXT",
            "source_history_id": "INTEGER",
            "currency": "TEXT",
        }
        for column, data_type in new_columns.items():
            if column not in existing_columns:
                conn.execute(
                    f"ALTER TABLE invoice_history ADD COLUMN {column} {data_type}"
                )

        # Separate human-review audit log. Automated decisions remain unchanged.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS review_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                reviewer_reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (history_id) REFERENCES invoice_history(id)
            )
            """
        )


def find_previous_submissions(vendor_id, invoice_number, exclude_history_id=None):
    """Find previous submissions, optionally excluding the item being corrected."""
    if not vendor_id or not invoice_number:
        return []

    query = """
        SELECT id, decision, created_at, invoice_fingerprint
        FROM invoice_history
        WHERE LOWER(TRIM(COALESCE(vendor_id, ''))) = LOWER(TRIM(?))
          AND LOWER(TRIM(COALESCE(invoice_number, ''))) = LOWER(TRIM(?))
    """
    params = [str(vendor_id), str(invoice_number)]
    if exclude_history_id is not None:
        query += " AND id != ?"
        params.append(int(exclude_history_id))
    query += " ORDER BY id DESC"

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(query, params).fetchall()


def find_near_duplicate(
    vendor_id, invoice_number, invoice_date, invoice_total, exclude_history_id=None
):
    """Find same-vendor/date/amount invoices with a different invoice number."""
    if not vendor_id or not invoice_number or not invoice_date or invoice_total is None:
        return None

    query = """
        SELECT invoice_number, decision, created_at
        FROM invoice_history
        WHERE LOWER(TRIM(COALESCE(vendor_id, ''))) = LOWER(TRIM(?))
          AND invoice_date = ?
          AND invoice_total IS NOT NULL
          AND ABS(invoice_total - ?) <= 0.01
          AND LOWER(TRIM(COALESCE(invoice_number, ''))) != LOWER(TRIM(?))
    """
    params = [str(vendor_id), str(invoice_date), float(invoice_total), str(invoice_number)]
    if exclude_history_id is not None:
        query += " AND id != ?"
        params.append(int(exclude_history_id))
    query += " ORDER BY id DESC LIMIT 1"

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(query, params).fetchone()


def get_previously_approved_total(po_number, exclude_history_id=None):
    """Sum approved invoices for a PO, excluding a row being revalidated if supplied."""
    if not po_number:
        return 0.0

    query = """
        SELECT COALESCE(SUM(invoice_total), 0)
        FROM invoice_history
        WHERE UPPER(TRIM(COALESCE(po_number, ''))) = UPPER(TRIM(?))
          AND decision = 'APPROVED'
    """
    params = [str(po_number)]
    if exclude_history_id is not None:
        query += " AND id != ?"
        params.append(int(exclude_history_id))

    with sqlite3.connect(DB_PATH) as conn:
        result = conn.execute(query, params).fetchone()
    return float(result[0] or 0.0)


def suggest_purchase_orders(invoice, purchase_orders):
    """Suggest open POs for the same vendor and show remaining tolerance balance.

    Suggestions are advisory only. The reviewer must verify the PO from the
    invoice, procurement record, GRN or other supporting evidence.
    """
    vendor_id = normalize_text(invoice.get("Vendor ID")).upper()
    vendor_name = normalize_text(invoice.get("Vendor Name"))
    invoice_total = to_number(invoice.get("Total Amount"))

    if not vendor_id:
        return [], "A vendor ID is needed before the system can safely suggest matching POs."

    vendor_rows = purchase_orders[
        purchase_orders["Vendor_ID"].astype(str).str.strip().str.upper() == vendor_id
    ].copy()

    if vendor_rows.empty:
        return [], f"No purchase orders were found for vendor ID {vendor_id}."

    vendor_rows = vendor_rows[
        vendor_rows["PO_Status"].astype(str).str.strip().str.lower() == "open"
    ]

    if vendor_rows.empty:
        return [], f"No open purchase orders were found for vendor ID {vendor_id}."

    candidates = []
    for _, po in vendor_rows.iterrows():
        po_number = str(po["PO_ID"]).strip()
        po_vendor_name = str(po["Vendor_Name"]).strip()
        vendor_approved = is_approved(po["Vendor_Approved"])
        name_matches = (
            not vendor_name
            or normalize_text(vendor_name) == normalize_text(po_vendor_name)
        )

        po_amount = to_number(po["PO_Amount"])
        tolerance = to_number(po["Tolerance_Percent"])
        previously_approved = get_previously_approved_total(po_number)

        if po_amount is not None and tolerance is not None:
            maximum_allowed = po_amount * (1 + tolerance / 100)
            remaining_allowable = maximum_allowed - previously_approved
        else:
            maximum_allowed = None
            remaining_allowable = None

        if not vendor_approved:
            assessment = "Blocked: vendor is not approved"
        elif not name_matches:
            assessment = "Warning: vendor name does not match"
        elif invoice_total is None:
            assessment = "Cannot assess: invoice total is missing"
        elif remaining_allowable is None:
            assessment = "Cannot assess: PO amount/tolerance is unavailable"
        elif invoice_total > remaining_allowable + 0.01:
            assessment = "Insufficient remaining PO balance"
        else:
            assessment = "Potential match — reviewer confirmation required"

        suitable = (
            vendor_approved
            and name_matches
            and invoice_total is not None
            and remaining_allowable is not None
            and invoice_total <= remaining_allowable + 0.01
        )

        candidates.append({
            "PO_ID": po_number,
            "Vendor_Name": po_vendor_name,
            "Vendor_ID": str(po["Vendor_ID"]).strip(),
            "PO_Amount": po_amount,
            "Tolerance_Percent": tolerance,
            "Previously_Approved": previously_approved,
            "Maximum_Allowed": maximum_allowed,
            "Remaining_Allowable": remaining_allowable,
            "Vendor_Approved": vendor_approved,
            "Vendor_Name_Match": name_matches,
            "Suitable_By_Automated_Checks": suitable,
            "Assessment": assessment,
        })

    candidates.sort(
        key=lambda item: (
            not item["Suitable_By_Automated_Checks"],
            -(item["Remaining_Allowable"] if item["Remaining_Allowable"] is not None else -1),
            item["PO_ID"],
        )
    )

    suitable_count = sum(1 for item in candidates if item["Suitable_By_Automated_Checks"])
    if suitable_count == 1:
        note = (
            "One PO passes the automated vendor, status and remaining-balance checks. "
            "This is only a suggestion; verify it against the invoice or procurement evidence."
        )
    elif suitable_count > 1:
        note = (
            f"{suitable_count} POs pass the automated screening. Compare the supporting records "
            "and have the reviewer select the correct one."
        )
    else:
        note = (
            "Open POs were found for this vendor, but none currently passes all automated "
            "screening checks. Review the reasons before choosing any PO."
        )

    return candidates, note


def save_invoice(invoice_data, decision, reason, source_history_id=None):
    """Save an invoice attempt and return its history ID.

    Manual corrections are saved as a new linked history row so the original
    NEEDS REVIEW decision remains visible for audit purposes.
    """
    fingerprint = create_invoice_fingerprint(invoice_data)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO invoice_history (
                vendor_id, invoice_number, po_number, invoice_total,
                decision, reason, created_at, vendor_name, invoice_date,
                subtotal, gst, invoice_fingerprint, source_history_id, currency
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                invoice_data.get("Vendor ID") or "",
                invoice_data.get("Invoice Number") or "",
                invoice_data.get("PO Number") or "",
                to_number(invoice_data.get("Total Amount")),
                decision,
                reason,
                created_at,
                invoice_data.get("Vendor Name") or "",
                normalize_invoice_date(invoice_data.get("Invoice Date")),
                to_number(invoice_data.get("Subtotal")),
                to_number(invoice_data.get("GST")),
                fingerprint,
                source_history_id,
                invoice_data.get("Currency") or "",
            ),
        )
        return int(cursor.lastrowid)


def save_review_action(history_id, action, reviewer_reason):
    """Record a human decision separately without overwriting AI history."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO review_actions (history_id, action, reviewer_reason, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                int(history_id),
                str(action),
                str(reviewer_reason).strip(),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )



def record_human_review_approval(history_id, reviewer_reason):
    """Record an explicit reviewer approval for a NEEDS REVIEW invoice.

    The automated validation result is preserved in the reason text and the
    separate review_actions table records who/what action was taken and why.
    This function cannot approve REJECTED or already-approved records.
    """
    note = str(reviewer_reason or "").strip()
    if not note:
        raise ValueError("A reviewer note is required before approving an invoice.")

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT decision, reason FROM invoice_history WHERE id = ?",
            (int(history_id),),
        ).fetchone()
        if row is None:
            raise ValueError("The selected invoice could not be found in history.")
        if str(row[0]).strip().upper() != "NEEDS REVIEW":
            raise ValueError("Only invoices currently awaiting review can be approved here.")

        original_reason = str(row[1] or "")
        updated_reason = (
            original_reason
            + "\n\nHuman review outcome: APPROVED after reviewer verification."
            + "\nReviewer note: " + note
        ).strip()
        conn.execute(
            """
            INSERT INTO review_actions (history_id, action, reviewer_reason, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (int(history_id), "HUMAN_APPROVED_AFTER_REVIEW", note, created_at),
        )
        updated = conn.execute(
            """
            UPDATE invoice_history
            SET decision = 'APPROVED', reason = ?
            WHERE id = ? AND decision = 'NEEDS REVIEW'
            """,
            (updated_reason, int(history_id)),
        )
        if updated.rowcount != 1:
            raise ValueError("The invoice status changed before approval; reload and review it again.")


def clear_invoice_history():
    """Clear invoice history and its review audit log for a fresh demonstration."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM review_actions")
        conn.execute("DELETE FROM invoice_history")
        conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('invoice_history', 'review_actions')")


# ============================================================
# 3. GENERAL HELPER FUNCTIONS
# ============================================================

def normalize_text(value):
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


def to_number(value):
    """Convert common currency strings to float; return None when invalid."""
    if value is None or pd.isna(value):
        return None
    try:
        cleaned = str(value).replace(",", "")
        cleaned = re.sub(
            r"(?i)\b(?:INR|AED|USD|EUR|GBP|CAD|AUD|JPY|SGD|SAR|QAR|KWD|BHD|OMR)\b",
            "",
            cleaned,
        )
        cleaned = cleaned.translate(str.maketrans({"₹": "", "$": "", "€": "", "£": ""}))
        return float(cleaned.strip())
    except (TypeError, ValueError):
        return None


def normalize_invoice_date(value):
    """Convert common invoice date formats into YYYY-MM-DD without swapping ISO dates."""
    if value is None or str(value).strip() == "":
        return ""
    raw = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", raw):
        parsed = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    else:
        parsed = pd.to_datetime(raw, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        return normalize_text(value)
    return parsed.strftime("%Y-%m-%d")


def create_invoice_fingerprint(invoice):
    """
    Fingerprint key business details, excluding invoice number.
    Invoice number is checked separately for exact duplicate submissions.
    """
    fields = [
        normalize_text(invoice.get("Vendor ID")),
        normalize_text(invoice.get("Vendor Name")),
        normalize_invoice_date(invoice.get("Invoice Date")),
        normalize_text(invoice.get("PO Number")),
    ]

    for field in ("Subtotal", "GST", "Total Amount"):
        amount = to_number(invoice.get(field))
        fields.append(f"{amount:.2f}" if amount is not None else "")

    fingerprint_data = "|".join(fields)
    return hashlib.sha256(fingerprint_data.encode("utf-8")).hexdigest()


def is_approved(value):
    return str(value).strip().lower() in {"true", "1", "yes", "approved"}


def format_inr(value, currency="INR"):
    """Format an amount using its currency instead of assuming every invoice is INR."""
    if value is None or pd.isna(value):
        return "Not found"
    currency = str(currency or "INR").strip().upper()
    if currency == "INR":
        return f"₹{float(value):,.2f}"
    return f"{currency} {float(value):,.2f}"


def unique_messages(messages):
    """Remove repeated decision reasons while preserving their order."""
    seen = set()
    result = []
    for message in messages:
        if message and message not in seen:
            seen.add(message)
            result.append(message)
    return result


# ============================================================
# 4. PDF EXTRACTION + OCR FALLBACK
# ============================================================

def extract_pdf_text(file_bytes, force_ocr=False):
    """Extract native PDF text and use Tesseract OCR for scanned pages."""
    page_texts = []
    page_methods = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf, pymupdf.open(
        stream=file_bytes,
        filetype="pdf",
    ) as ocr_document:
        if len(pdf.pages) != ocr_document.page_count:
            raise ValueError("The PDF page count could not be read consistently.")

        for page_index, pdf_page in enumerate(pdf.pages):
            page_number = page_index + 1
            native_text = pdf_page.extract_text() or ""
            use_ocr = force_ocr or len(native_text.strip()) < 40

            if use_ocr:
                if not TESSERACT_EXE:
                    raise FileNotFoundError(
                        "Tesseract OCR was not found. On Windows, install Tesseract; "
                        "on Streamlit Cloud, include 'tesseract-ocr' in packages.txt."
                    )

                try:
                    languages = pytesseract.get_languages(config="")
                    if "eng" not in languages:
                        raise RuntimeError(
                            "Tesseract is installed, but its English ('eng') language "
                            "data is unavailable. Install the English language pack."
                        )

                    pixmap = ocr_document[page_index].get_pixmap(
                        dpi=300,
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                    )
                    page_image = Image.frombytes(
                        "RGB",
                        (pixmap.width, pixmap.height),
                        pixmap.samples,
                    )
                    page_text = pytesseract.image_to_string(
                        page_image,
                        lang="eng",
                        config="--psm 4",
                    ) or ""
                except Exception as error:
                    raise RuntimeError(f"Tesseract OCR failed on page {page_number}: {error}") from error

                page_methods.append(f"Page {page_number}: Tesseract OCR (PSM 4)")
                if not page_text.strip() and native_text.strip():
                    page_text = native_text
                    page_methods[-1] += " (native text retained)"
            else:
                page_text = native_text
                page_methods.append(f"Page {page_number}: Native PDF text")

            page_texts.append(f"--- Page {page_number} ---\n{page_text.strip()}")

    return "\n\n".join(page_texts), page_methods


# ============================================================
# 5. INVOICE FIELD EXTRACTION
# ============================================================

FIELD_LABELS = [
    "vendor name", "supplier name", "vendor id", "vendor code",
    "supplier id", "invoice number", "invoice no", "bill number",
    "bill no", "invoice date", "date", "currency", "po number", "po no",
    "purchase order number", "purchase order no", "purchase order",
    "goods / services subtotal", "subtotal", "taxable value",
    "gst amount", "gst", "vat amount", "vat", "tax amount", "total tax", "total amount",
    "invoice total", "grand total", "total due", "amount payable",
    "net amount", "total",
]

AMOUNT_LABELS = [
    "goods / services subtotal", "subtotal", "taxable value",
    "gst amount", "gst", "vat amount", "vat", "sales tax",
    "tax amount", "total tax", "total amount", "invoice total",
    "grand total", "total due", "amount payable", "net amount", "total",
]


def _label_regex(label):
    """Build a safe case-insensitive label expression."""
    escaped = re.escape(label).replace(r"\ ", r"\s+")
    return re.compile(rf"(?i)^\s*{escaped}\s*(?::|[-–])\s*(.*?)\s*$")


def _line_starts_with_known_label(line):
    for label in sorted(FIELD_LABELS, key=len, reverse=True):
        escaped_label = re.escape(label).replace(r"\ ", r"\s+")

        pattern = re.compile(
            rf"(?i)^\s*{escaped_label}\s*(?::|[-–])"
        )

        if pattern.search(line):
            return True

    return False

def extract_label(text, labels):
    """Extract a text field from 'Label: value' or a label on the line above it."""
    if isinstance(labels, str):
        labels = [labels]

    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    ordered_labels = sorted(labels, key=len, reverse=True)

    for index, line in enumerate(lines):
        for label in ordered_labels:
            match = _label_regex(label).match(line)
            if match:
                value = match.group(1).strip(" \t:–-")
                if value:
                    return value

                # Some OCR/PDF layouts put the value on the following line.
                for next_line in lines[index + 1:index + 4]:
                    if not next_line:
                        continue
                    if _line_starts_with_known_label(next_line):
                        break
                    if next_line.lower() in {"description", "amount (inr)"}:
                        continue
                    return next_line

            # Also support a standalone label without a colon, with its value below.
            escaped_label = re.escape(label).replace(r"\ ", r"\s+")
            standalone = re.compile(
                rf"(?i)^\s*{escaped_label}\s*$"
            )
            if standalone.match(line):
                for next_line in lines[index + 1:index + 4]:
                    if not next_line:
                        continue
                    if _line_starts_with_known_label(next_line):
                        break
                    if next_line.lower() in {"description", "amount (inr)"}:
                        continue
                    return next_line
    return None


def _extract_amount_candidates(text):
    """Return numeric tokens from a line, excluding percentage rates."""
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*%", " ", text)
    cleaned = re.sub(
        r"(?i)\b(?:INR|AED|USD|EUR|GBP|CAD|AUD|JPY|SGD|SAR|QAR|KWD|BHD|OMR)\b",
        " ",
        cleaned,
    )
    cleaned = cleaned.translate(str.maketrans({"₹": " ", "$": " ", "€": " ", "£": " "}))
    return re.findall(r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d{1,2})?(?![A-Za-z0-9])", cleaned, flags=re.I)


def _find_amount_label_on_line(line):
    """Return the longest recognized amount label and its end position."""
    matches = []
    for label in AMOUNT_LABELS:
        pattern = re.compile(
            r"(?i)(?<![A-Za-z])" + re.escape(label).replace(r"\ ", r"\s+") + r"(?![A-Za-z])"
        )
        match = pattern.search(line)
        if match:
            matches.append((len(label), label, match.end(), match.start()))
    if not matches:
        return None
    _, label, end_position, start_position = max(matches, key=lambda item: item[0])
    return label, start_position, end_position


def extract_amount(text, labels):
    """
    Extract an amount after a label, including PDFs whose table extraction
    places several row labels first and their amounts in a following block.
    """
    if isinstance(labels, str):
        labels = [labels]
    target_labels = {item.lower() for item in labels}
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]

    occurrences = []
    for line_index, line in enumerate(lines):
        found = _find_amount_label_on_line(line)
        if found:
            label, start_position, end_position = found
            occurrences.append({
                "line_index": line_index,
                "label": label.lower(),
                "start": start_position,
                "end": end_position,
                "line": line,
            })

    target_position = None
    exact_matches = [
        index for index, item in enumerate(occurrences)
        if item["label"] in target_labels
    ]
    # A column heading such as the word "Total" has no value on its line.
    # Prefer the last matching label that has a numeric value after it.
    exact_with_amount = [
        index for index in exact_matches
        if _extract_amount_candidates(
            occurrences[index]["line"][occurrences[index]["end"]:]
        )
    ]
    if exact_with_amount:
        target_position = exact_with_amount[-1]
    elif exact_matches:
        target_position = exact_matches[0]

    if target_position is None:
        # Allow a shorter target label to match a longer canonical row label,
        # e.g. "Subtotal" matching "Goods / Services Subtotal".
        partial_matches = [
            index for index, item in enumerate(occurrences)
            if any(
                target in item["label"] or item["label"] in target
                for target in target_labels
            )
        ]
        partial_with_amount = [
            index for index in partial_matches
            if _extract_amount_candidates(
                occurrences[index]["line"][occurrences[index]["end"]:]
            )
        ]
        if partial_with_amount:
            target_position = partial_with_amount[-1]
        elif partial_matches:
            target_position = partial_matches[0]

    if target_position is None:
        return None

    target = occurrences[target_position]
    target_line_index = target["line_index"]

    # First choice: amount printed on the same line as the field label.
    same_line_amounts = _extract_amount_candidates(target["line"][target["end"]:])
    if same_line_amounts:
        parsed = [to_number(value) for value in same_line_amounts]
        parsed = [value for value in parsed if value is not None]
        if parsed:
            return parsed[-1]

    # Form a block of adjacent amount labels. Some PDF extractors place
    # multiple labels together and then list their numeric values underneath.
    group_start = target_position
    while group_start > 0:
        previous_line = occurrences[group_start - 1]["line_index"]
        current_line = occurrences[group_start]["line_index"]
        if current_line - previous_line <= 1:
            group_start -= 1
        else:
            break

    group_end = target_position
    while group_end + 1 < len(occurrences):
        current_line = occurrences[group_end]["line_index"]
        next_line = occurrences[group_end + 1]["line_index"]
        if next_line - current_line <= 1:
            group_end += 1
        else:
            break

    group = occurrences[group_start:group_end + 1]
    target_offset = target_position - group_start

    if len(group) > 1:
        last_group_line = group[-1]["line_index"]
        grouped_amounts = []
        for line in lines[last_group_line + 1:last_group_line + 7]:
            if _line_starts_with_known_label(line):
                break
            if line.lower() in {"description", "amount", "amount (inr)", "inr", "rate"}:
                continue
            grouped_amounts.extend(_extract_amount_candidates(line))
            if len(grouped_amounts) >= len(group):
                break

        if len(grouped_amounts) >= len(group):
            value = to_number(grouped_amounts[target_offset])
            if value is not None:
                return value

    # For a single label, look only as far as the next amount label. If there
    # is no following label, inspect a short window to avoid reading invoice
    # numbers or dates from explanatory text farther down the page.
    next_occurrence_position = target_position + 1
    next_label_line = (
        occurrences[next_occurrence_position]["line_index"]
        if next_occurrence_position < len(occurrences)
        else min(len(lines), target_line_index + 4)
    )
    between_amounts = []
    for line in lines[target_line_index + 1:next_label_line]:
        if line.lower() in {"description", "amount", "amount (inr)", "inr", "rate"}:
            continue
        between_amounts.extend(_extract_amount_candidates(line))
    if between_amounts:
        parsed = [to_number(value) for value in between_amounts]
        parsed = [value for value in parsed if value is not None]
        if parsed:
            return parsed[-1]

    # Final fallback for formats with a lone label and a value on the next line.
    fallback_end = min(len(lines), target_line_index + 4)
    fallback_amounts = []
    for line in lines[target_line_index + 1:fallback_end]:
        if _line_starts_with_known_label(line):
            break
        if line.lower() in {"description", "amount", "amount (inr)", "inr", "rate"}:
            continue
        fallback_amounts.extend(_extract_amount_candidates(line))
    parsed = [to_number(value) for value in fallback_amounts]
    parsed = [value for value in parsed if value is not None]
    return parsed[-1] if parsed else None


def _first_regex_value(text, patterns):
    """Try ordered layout-independent patterns and return the first value."""
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            value = match.group(1).strip(" \t:;,#-–")
            if value:
                return value
    return None



def _clean_field_value(value):
    if not value:
        return None

    value = re.sub(r"\s+", " ", str(value)).strip(" \t:;,#-–")

    # Stop extraction when another invoice field begins.
    value = re.split(
        r"\s+(?="
        r"(?:Invoice\s*(?:No|Number|Date)"
        r"|PO\s*(?:No|Number)"
        r"|Order\s*Ref(?:erence)?"
        r"|Currency"
        r"|Description"
        r"|Payment\s*Terms)"
        r"\b)",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    return value.strip(" \t:;,#-–") or None


def _clean_vendor_name(value):
    """Remove a copied field label from a vendor name without altering the name."""
    value = _clean_field_value(value)
    if not value:
        return None
    value = re.sub(r"^(?:Vendor|Supplier|Seller)\s*:\s*", "", value, flags=re.IGNORECASE)
    return value.strip() or None


def _is_vendor_candidate(line):
    """Reject page markers, invoice metadata, address lines and fixture notices."""
    value = re.sub(r"\s+", " ", str(line or "")).strip()
    if not value or len(value) > 100:
        return False

    # extract_pdf_text adds markers such as "--- Page 1 ---" before each page.
    # These markers must never be mistaken for the supplier's legal name.
    if re.fullmatch(
        r"[-–—\s]*page\s+\d+(?:\s+of\s+\d+)?[-–—\s]*",
        value,
        flags=re.IGNORECASE,
    ):
        return False
    if re.search(
        r"(?i)^(?:synthetic|fictional document|for software testing|demo fixture|tax invoice|commercial invoice|proforma invoice)",
        value,
    ):
        return False
    if re.search(
        r"(?i)^(?:invoice|inv\.?|date|due date|currency|vendor id|vendor code|supplier id|po\b|purchase order|bill to|ship to|address|email|phone|tel|tax id|vat id)\s*[:#.-]",
        value,
    ):
        return False
    if re.search(r"(?i)@|https?://|\b(?:warehouse|street|road|avenue|postcode|postal code|united arab emirates)\b", value):
        return False
    if re.fullmatch(r"[\W_]+", value):
        return False
    return bool(re.search(r"[A-Za-z]", value))


def extract_invoice_fields(text):
    """Extract common invoice fields across varied labels and PDF layouts.

    This is rule-based extraction, not a guarantee for every vendor template.
    Ambiguous or absent values remain None for human review.
    """
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]
    normalized = "\n".join(lines)

    # Do not use bare "Vendor" or "Supplier" labels: they also match
    # "Vendor ID" / "Supplier ID" and can return an ID as the company name.
    vendor_name = extract_label(normalized, [
        # Exact "Vendor:" / "Supplier:" labels are common in simpler invoices.
        # These do not match "Vendor ID:" because extract_label requires the
        # selected label to be immediately followed by a colon or dash.
        "Vendor Name", "Supplier Name", "Seller Name", "Vendor", "Supplier", "From"
    ])
    if not vendor_name:
        # Some suppliers print their legal name above the TAX INVOICE heading.
        heading_index = next(
            (i for i, line in enumerate(lines[:20])
             if re.fullmatch(r"(?:TAX\s+)?(?:COMMERCIAL\s+)?INVOICE", line, re.I)),
            None,
        )
        if heading_index is not None:
            for candidate in lines[:heading_index]:
                if _is_vendor_candidate(candidate):
                    vendor_name = candidate
                    break

    if not vendor_name:
        # Other layouts put the supplier name immediately below the invoice heading.
        for index, line in enumerate(lines[:12]):
            if re.fullmatch(r"(?:TAX\s+)?(?:COMMERCIAL\s+)?INVOICE", line, re.I):
                for candidate in lines[index + 1:index + 6]:
                    if _is_vendor_candidate(candidate) and not _line_starts_with_known_label(candidate):
                        vendor_name = candidate
                        break
                if vendor_name:
                    break
    if not vendor_name:
        # Header-style layouts: "Acme Supplies | TAX INVOICE" or "Acme Supplies, TAX INVOICE".
        for line in lines[:12]:
            match = re.search(r"^(.{2,90}?)\s*[,|–-]?\s+(?:TAX\s+)?(?:COMMERCIAL\s+)?INVOICE\b", line, re.I)
            if match:
                candidate = match.group(1).strip(" ,|-")
                if not re.search(r"^(?:tax|commercial|proforma)\s*$", candidate, re.I):
                    vendor_name = candidate
                    break

    invoice_number = extract_label(normalized, [
        "Invoice Number", "Invoice No", "Inv Number", "Inv No", "Bill Number", "Bill No", "Document Number"
    ]) or _first_regex_value(normalized, [
        r"(?im)^\s*Invoice\s*[:#]\s*([A-Z0-9][A-Z0-9/_-]{2,})\s*$",
        r"\b(?:Invoice|Inv|Bill|Document)\s*(?:Number|No\.?|#)\s*[:#.-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})"
    ])

    invoice_date = extract_label(normalized, ["Invoice Date", "Bill Date", "Document Date", "Date of Issue"]) or _first_regex_value(normalized, [
        r"(?im)^\s*Date\s*[:#.-]?\s*(\d{4}-\d{1,2}-\d{1,2})\s*$",
        r"(?im)^\s*Date\s*[:#.-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\s*$",
        r"(?im)^\s*Date\s*[:#.-]?\s*(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\s*$",
        r"(?im)^\s*Date\s*[:#.-]?\s*([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\s*$",
        r"\b(?:Invoice|Bill|Document|Issue)\s*Date\s*[:#.-]?\s*(\d{4}-\d{1,2}-\d{1,2})",
        r"\b(?:Invoice|Bill|Document|Issue)\s*Date\s*[:#.-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})",
        r"\b(?:Invoice|Bill|Document|Issue)\s*Date\s*[:#.-]?\s*(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
        r"\b(?:Invoice|Bill|Document|Issue)\s*Date\s*[:#.-]?\s*([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
    ])

    po_number = extract_label(normalized, [
        "Purchase Order Number", "Purchase Order No", "PO Number", "PO No", "Purchase Order", "Order Ref", "Order Reference", "Customer PO"
    ]) or _first_regex_value(normalized, [
        r"\b(?:Purchase\s*Order|P\.?O\.?|PO|Order\s*(?:Ref(?:erence)?|No\.?))\s*(?:Number|No\.?|#|Ref(?:erence)?)?\s*[:#.-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})"
    ])

    # Amount labels include common international wording. Never infer tax from a rate alone.
    subtotal = extract_amount(normalized, [
        "Goods / Services Subtotal", "Subtotal", "Sub Total", "Taxable Value", "Net Before Tax", "Amount Before Tax", "Total Excluding Tax"
    ])
    gst = extract_amount(normalized, [
        "GST Amount", "Total GST", "CGST", "SGST", "IGST", "VAT Amount", "Sales Tax", "Total Tax", "Tax Amount", "VAT", "GST"
    ])
    total = extract_amount(normalized, [
        "Total Amount", "Invoice Total", "Grand Total", "Total Due", "Amount Payable", "Balance Due", "Amount Due", "Total Incl Tax", "Total Including Tax", "Net Amount", "Total"
    ])

    currency = _first_regex_value(normalized, [
        r"(?im)^\s*Currency\s*[:#.-]\s*([A-Z]{3})\s*$",
    ])
    if not currency:
        currency_match = re.search(
            r"(?i)\b(INR|AED|USD|EUR|GBP|CAD|AUD|JPY|SGD|SAR|QAR|KWD|BHD|OMR)\b",
            normalized,
        )
        if currency_match:
            currency = currency_match.group(1).upper()
        elif "₹" in normalized:
            currency = "INR"

    return {
        "Vendor Name": _clean_vendor_name(vendor_name),
        "Vendor ID": _clean_field_value(extract_label(normalized, ["Vendor ID", "Vendor Code", "Supplier ID", "Supplier Code"])),
        "Invoice Number": _clean_field_value(invoice_number),
        "Invoice Date": _clean_field_value(invoice_date),
        "PO Number": _clean_field_value(po_number),
        "Subtotal": subtotal,
        "GST": gst,
        "Total Amount": total,
        "Currency": currency.upper() if currency else None,
    }



def extract_tabular_line_items_from_text(invoice_text):
    """Read common invoice rows, including optional SKU and unit columns."""
    parsed = []
    number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
    currency = r"(?:(?:INR|AED|USD|EUR|GBP|CAD|AUD|JPY|SGD|SAR|QAR|KWD|BHD|OMR|₹|\$|€|£)\s*)?"
    money = rf"{currency}{number}"
    units = r"(?:EA|EACH|PCS?|UNITS?|NOS|SET|SETS|BOX|BOXES|PACK|PACKS|REAM|REAMS|KG|G|L|ML|M|CM|MM)"
    row_pattern = re.compile(
        rf"^\s*(?P<prefix>.+?)\s+(?P<quantity>{number})\s+(?:(?P<unit>{units})\s+)?(?P<unit_price>{money})\s+(?P<amount>{money})\s*$",
        re.IGNORECASE,
    )

    def numeric(value):
        result = to_number(value)
        return result

    for raw_line in str(invoice_text or "").splitlines():
        match = row_pattern.match(raw_line.strip())
        if not match:
            continue
        prefix = re.sub(r"\s+", " ", match.group("prefix")).strip(" |\t:-")
        if not prefix or re.search(r"(?i)description|subtotal|total|gst|vat|tax|amount", prefix):
            continue

        tokens = prefix.split()
        item_code = None
        # Remove a printed row serial number such as "1" or "02".
        if len(tokens) > 1 and re.fullmatch(r"\d{1,3}[.)]?", tokens[0]):
            tokens = tokens[1:]
        # Detect a separate SKU/code such as SUP-WAT-330 without mistaking A4 for a code.
        if len(tokens) > 1 and re.fullmatch(r"(?=.*[A-Z])(?=.*\d)[A-Z0-9][A-Z0-9._/-]{3,}", tokens[0], re.I):
            item_code = tokens[0]
            tokens = tokens[1:]
        description = " ".join(tokens).strip()

        quantity = numeric(match.group("quantity"))
        unit_price = numeric(match.group("unit_price"))
        amount = numeric(match.group("amount"))
        if not description or quantity is None or unit_price is None or amount is None:
            continue
        item = {
            "description": description,
            "quantity": quantity,
            "unit_price": unit_price,
            "amount": amount,
        }
        if item_code:
            item["item_code"] = item_code
        if match.group("unit"):
            item["unit"] = match.group("unit").upper()
        parsed.append(item)
    return parsed


def extract_invoice_fields_with_ai(invoice_text, use_ai=True):
    """Run fast deterministic extraction first and invoke Ollama only if needed."""
    rule_data = extract_invoice_fields(invoice_text)
    text_line_items = extract_tabular_line_items_from_text(invoice_text)
    metadata = {
        "method": "Rule-based extraction",
        "ai_result": None,
        "warnings": [],
        "informational": [],
        "line_items": text_line_items,
        "currency": rule_data.get("Currency"),
        "due_date": None,
    }

    # Do not spend time on the local model when the core header and table were read.
    core_fields = ("Vendor Name", "Invoice Number", "Invoice Date", "Total Amount")
    missing_core = [field for field in core_fields if not rule_data.get(field)]
    needs_ai = bool(missing_core) or not text_line_items
    if not use_ai or not needs_ai:
        metadata["method"] = (
            "Rule-based extraction (AI fallback not needed)"
            if use_ai else "Rule-based extraction (AI disabled)"
        )
        if missing_core:
            metadata["informational"].append(
                "The rule-based parser did not find: " + ", ".join(missing_core) + "."
            )
        if not text_line_items:
            metadata["informational"].append(
                "No standard table rows were identified by the deterministic line-item parser."
            )
        return rule_data, metadata

    if extract_invoice_with_ai is None:
        metadata["informational"].append(
            "AI fallback is unavailable; the extracted fields are being evaluated by the normal validation rules. "
            f"Details: {AI_IMPORT_ERROR}"
        )
        return rule_data, metadata

    try:
        ai_data = extract_invoice_with_ai(invoice_text)
    except Exception as error:
        metadata["informational"].append(
            "AI fallback failed; the rule-based extraction is retained and business validation continues. "
            f"Details: {error}"
        )
        return rule_data, metadata

    metadata["method"] = "Rule-based extraction + conditional local AI fallback (Ollama / qwen3:1.7b)"
    metadata["ai_result"] = ai_data
    ai_line_items = ai_data.get("line_items") or []
    metadata["line_items"] = text_line_items if text_line_items else ai_line_items
    metadata["currency"] = rule_data.get("Currency") or ai_data.get("currency")
    metadata["due_date"] = ai_data.get("due_date")

    ai_to_app_fields = {
        "vendor_name": "Vendor Name",
        "vendor_id": "Vendor ID",
        "invoice_number": "Invoice Number",
        "invoice_date": "Invoice Date",
        "po_number": "PO Number",
        "subtotal": "Subtotal",
        "tax_amount": "GST",
        "total": "Total Amount",
        "currency": "Currency",
    }
    merged = dict(rule_data)
    amount_fields = {"Subtotal", "GST", "Total Amount"}

    for ai_key, app_key in ai_to_app_fields.items():
        ai_value = ai_data.get(ai_key)
        rule_value = rule_data.get(app_key)
        if app_key == "Vendor Name":
            ai_value = _clean_vendor_name(ai_value)
            rule_value = _clean_vendor_name(rule_value)
        if ai_value is None or str(ai_value).strip() == "":
            continue

        if rule_value is not None and str(rule_value).strip() != "":
            if app_key in amount_fields:
                same = (
                    to_number(ai_value) is not None
                    and to_number(rule_value) is not None
                    and abs(to_number(ai_value) - to_number(rule_value)) <= 0.02
                )
            elif app_key == "Invoice Date":
                same = normalize_invoice_date(ai_value) == normalize_invoice_date(rule_value)
            else:
                same = normalize_text(ai_value) == normalize_text(rule_value)
            if not same:
                metadata["informational"].append(
                    f"AI and deterministic extraction differed on {app_key}; "
                    f"the value read directly from PDF text was retained ({rule_value})."
                )
        else:
            merged[app_key] = ai_value

    # Model notes are not automatically treated as business failures. Only notes
    # explicitly describing uncertainty become warnings; all other notes remain visible.
    uncertainty_terms = (
        "unclear", "ambiguous", "uncertain", "illegible", "not visible",
        "cannot determine", "could not determine", "missing", "unreadable",
    )
    for note in ai_data.get("extraction_notes") or []:
        note_text = str(note).strip()
        if not note_text:
            continue
        if text_line_items and re.search(r"(?i)quantity.*amount|amount.*quantity", note_text):
            metadata["informational"].append(
                "A model line-item note was checked against the PDF table; the directly parsed row was retained."
            )
        elif any(term in note_text.casefold() for term in uncertainty_terms):
            metadata["warnings"].append("AI extraction uncertainty: " + note_text)
        else:
            metadata["informational"].append("AI note: " + note_text)

    line_items = metadata["line_items"]
    if line_items:
        line_amounts = [to_number(item.get("amount")) for item in line_items]
        if all(value is not None for value in line_amounts):
            item_sum = round(sum(line_amounts), 2)
            extracted_subtotal = to_number(merged.get("Subtotal"))
            if extracted_subtotal is not None and abs(item_sum - extracted_subtotal) > 0.02:
                metadata["warnings"].append(
                    "Line-item amounts sum to "
                    f"{format_inr(item_sum, merged.get('Currency') or 'INR')}, but the extracted subtotal is "
                    f"{format_inr(extracted_subtotal, merged.get('Currency') or 'INR')}. Verify the item rows and subtotal."
                )

    metadata["warnings"] = unique_messages(metadata["warnings"])
    metadata["informational"] = unique_messages(metadata["informational"])
    return merged, metadata


def resolve_vendor_id_from_master(invoice_data, purchase_orders):
    """Resolve a missing ID only for one exact vendor-name-to-ID master match."""
    if invoice_data.get("Vendor ID"):
        return None
    vendor = normalize_text(invoice_data.get("Vendor Name")).casefold()
    if not vendor:
        return None
    matches = purchase_orders[
        purchase_orders["Vendor_Name"].astype(str).str.strip().str.casefold() == vendor
    ]
    ids = matches["Vendor_ID"].dropna().astype(str).str.strip().unique()
    if len(ids) == 1 and ids[0] and ids[0].casefold() != "nan":
        invoice_data["Vendor ID"] = ids[0]
        return f"Resolved from vendor master by exact vendor-name match: {ids[0]} (not printed on invoice)."
    return None


# ============================================================
# 6. PO DATASET
# ============================================================

@st.cache_data
def load_purchase_orders(file_modified_time=None):
    """Load and validate the PO CSV. File modification time refreshes the cache."""
    if not PO_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {PO_FILE.name}. Keep it in the same folder as app.py."
        )

    required_columns = {
        "PO_ID", "Vendor_Name", "Vendor_ID", "Vendor_Approved",
        "PO_Amount", "Currency", "Tolerance_Percent", "PO_Status",
    }
    data = pd.read_csv(PO_FILE)
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "The PO dataset is missing these columns: "
            + ", ".join(sorted(missing_columns))
        )

    data = data.copy()
    data["PO_ID"] = data["PO_ID"].astype(str).str.strip()
    data["Vendor_ID"] = data["Vendor_ID"].astype(str).str.strip()
    data["Vendor_Name"] = data["Vendor_Name"].astype(str).str.strip()
    data["PO_Amount"] = pd.to_numeric(data["PO_Amount"], errors="coerce")
    data["Tolerance_Percent"] = pd.to_numeric(
        data["Tolerance_Percent"], errors="coerce"
    )
    return data


# ============================================================
# 7. INVOICE VALIDATION RULES
# ============================================================

def validate_invoice(
    invoice, purchase_orders, exclude_history_id=None, manual_correction=False,
    corrected_fields=None, po_human_confirmed=False,
):
    review_reasons = []
    rejection_reasons = []
    checks = []
    po_summary = None
    decision_notes = []

    invoice_currency = str(invoice.get("Currency") or "").strip().upper()
    def money(value):
        return format_inr(value, invoice_currency or "INR")

    def add_check(name, status, details):
        checks.append({
            "Validation Check": name,
            "Status": status,
            "Details": details,
        })

    # CHECK 1: REQUIRED FIELDS
    required_fields = [
        "Vendor Name", "Vendor ID", "Invoice Number", "Invoice Date",
        "PO Number", "Total Amount",
    ]
    missing_fields = [
        field for field in required_fields
        if invoice.get(field) is None or str(invoice.get(field)).strip() == ""
    ]
    if missing_fields:
        review_reasons.append("Missing required fields: " + ", ".join(missing_fields))
        add_check("Required Fields", "REVIEW", "Missing: " + ", ".join(missing_fields))
    else:
        add_check("Required Fields", "PASS", "All required fields are available.")

    # CHECK 2: EXACT DUPLICATES AND CORRECTED RESUBMISSIONS
    vendor_id = invoice.get("Vendor ID")
    invoice_number = invoice.get("Invoice Number")
    invoice_date = normalize_invoice_date(invoice.get("Invoice Date"))
    invoice_total = to_number(invoice.get("Total Amount"))
    invoice_fingerprint = create_invoice_fingerprint(invoice)

    previous_submissions = find_previous_submissions(
        vendor_id, invoice_number, exclude_history_id=exclude_history_id
    )
    corrected_resubmission = False
    skip_po_amount_check = False

    if not vendor_id or not invoice_number:
        add_check(
            "Duplicate Detection", "REVIEW",
            "Vendor ID or invoice number is missing. Duplicate detection cannot be completed.",
        )
    elif previous_submissions:
        latest_submission = previous_submissions[0]
        previous_approved = next(
            (row for row in previous_submissions if row["decision"] == "APPROVED"),
            None,
        )

        # A previously approved invoice number must never be approved again.
        if previous_approved:
            rejection_reasons.append(
                "Duplicate invoice detected. A previous submission with this vendor ID "
                "and invoice number was approved."
            )
            skip_po_amount_check = True
            add_check(
                "Duplicate Detection", "FAIL",
                f"Previously approved on {previous_approved['created_at']}.",
            )
        elif manual_correction:
            # The reviewer is explicitly revalidating an existing NEEDS REVIEW item.
            # Other non-approved attempts for the same invoice number should not
            # block this correction; a previously approved attempt still blocks it.
            add_check(
                "Duplicate Detection", "PASS",
                "Manual revalidation of an existing invoice. Previous non-approved "
                "review attempts are not treated as a new duplicate submission.",
            )
        elif latest_submission["decision"] == "NEEDS REVIEW":
            review_reasons.append(
                "This invoice has already been submitted and is currently awaiting manual review."
            )
            skip_po_amount_check = True
            add_check(
                "Duplicate Detection", "REVIEW",
                f"Already pending as invoice {invoice_number}. "
                f"Previous submission: {latest_submission['created_at']}.",
            )
        elif latest_submission["decision"] == "REJECTED":
            previous_fingerprint = latest_submission["invoice_fingerprint"]
            if not previous_fingerprint:
                review_reasons.append(
                    "A previous rejected submission exists, but its original details "
                    "are unavailable for comparison."
                )
                skip_po_amount_check = True
                add_check(
                    "Duplicate Detection", "REVIEW",
                    "Previous invoice history predates fingerprint tracking. Manual comparison is required.",
                )
            elif previous_fingerprint == invoice_fingerprint:
                rejection_reasons.append(
                    "Unchanged resubmission of a previously rejected invoice. "
                    "No business details have changed."
                )
                skip_po_amount_check = True
                add_check(
                    "Duplicate Detection", "FAIL",
                    "The previously rejected invoice has been resubmitted without detected corrections.",
                )
            else:
                corrected_resubmission = True
                add_check(
                    "Duplicate Detection", "PASS",
                    "Corrected resubmission detected. Business details changed since the previous rejection. "
                    "Proceeding with normal validation.",
                )
        else:
            review_reasons.append(
                "A previous submission exists and requires manual verification."
            )
            skip_po_amount_check = True
            add_check(
                "Duplicate Detection", "REVIEW",
                f"Previous status: {latest_submission['decision']}.",
            )
    else:
        add_check(
            "Duplicate Detection", "PASS",
            "No previous submission with this vendor ID and invoice number was found.",
        )

    if corrected_resubmission:
        decision_notes.append(
            "Corrected resubmission of a previously rejected invoice. "
            "The updated details were sent through normal validation."
        )

    if manual_correction:
        changed = ", ".join(corrected_fields or [])
        suffix = f" Updated fields: {changed}." if changed else ""
        decision_notes.append(
            "A human reviewer corrected the extracted invoice information and "
            "the invoice was revalidated against the duplicate, vendor and PO rules."
            + suffix
        )
        add_check(
            "Human Review / Manual Correction", "PASS",
            "Reviewer-submitted values were sent through the complete validation process."
            + suffix,
        )

    if manual_correction and po_human_confirmed and "PO Number" in (corrected_fields or []):
        add_check(
            "Human PO Confirmation", "PASS",
            "The reviewer confirmed the selected PO against supporting business records. "
            "Automated vendor, status and amount checks still apply.",
        )
        decision_notes.append(
            "The PO reference was confirmed by a human reviewer; automated procurement checks were still applied."
        )

    # CHECK 3: NEAR-DUPLICATE DETECTION
    near_duplicate = find_near_duplicate(
        vendor_id, invoice_number, invoice_date, invoice_total,
        exclude_history_id=exclude_history_id,
    )
    if near_duplicate:
        review_reasons.append(
            "Possible near-duplicate invoice detected. The same vendor previously submitted "
            "an invoice with the same date and amount but a different invoice number."
        )
        add_check(
            "Near-Duplicate Detection", "REVIEW",
            f"Similar previous invoice: {near_duplicate['invoice_number']}; "
            f"previous status: {near_duplicate['decision']}; "
            f"submitted on {near_duplicate['created_at']}. Human verification required.",
        )
    else:
        add_check(
            "Near-Duplicate Detection", "PASS",
            "No matching vendor, invoice date and amount combination with a different invoice number was found.",
        )

    # CHECK 4: TAX ARITHMETIC (performed even if PO matching fails)
    subtotal = to_number(invoice.get("Subtotal"))
    gst = to_number(invoice.get("GST"))
    if subtotal is not None and gst is not None and invoice_total is not None:
        calculated_total = round(subtotal + gst, 2)
        difference = abs(calculated_total - invoice_total)
        if difference <= 0.02:
            add_check(
                "Tax Calculation", "PASS",
                f"Subtotal + GST = {money(calculated_total)}.",
            )
        else:
            review_reasons.append("Subtotal plus GST does not equal invoice total.")
            add_check(
                "Tax Calculation", "REVIEW",
                f"Calculated: {money(calculated_total)}; invoice total: {money(invoice_total)}.",
            )
    else:
        review_reasons.append("Subtotal, GST or total amount could not be extracted.")
        add_check("Tax Calculation", "REVIEW", "One or more amounts are missing.")

    # CHECK 5: PURCHASE ORDER MATCHING
    po_number = invoice.get("PO Number")
    normalized_po_number = str(po_number or "").strip().upper()
    po_ids = purchase_orders["PO_ID"].astype(str).str.strip().str.upper()
    matching_po = purchase_orders[po_ids == normalized_po_number]

    if matching_po.empty:
        review_reasons.append("Purchase order not found in the PO database.")
        add_check("PO Matching", "REVIEW", f"PO {po_number or 'not provided'} was not found.")
    else:
        po = matching_po.iloc[0]
        add_check("PO Matching", "PASS", f"Matched with {po['PO_ID']}.")
        po_currency = str(po.get("Currency") or "").strip().upper()
        if invoice_currency and po_currency and invoice_currency == po_currency:
            add_check("Currency Matching", "PASS", f"Invoice and PO both use {invoice_currency}.")
        elif invoice_currency and po_currency:
            review_reasons.append(
                f"Currency mismatch: invoice uses {invoice_currency}, but PO uses {po_currency}. "
                "PO amount comparison was skipped."
            )
            skip_po_amount_check = True
            add_check(
                "Currency Matching", "REVIEW",
                f"Invoice currency: {invoice_currency}; PO currency: {po_currency}.",
            )
        elif not invoice_currency and po_currency:
            # The invoice may omit a currency label. Once its explicit PO is matched,
            # use the PO's contractual currency as the comparison basis and disclose
            # that it was inferred rather than printed on the invoice.
            invoice_currency = po_currency
            invoice["Currency"] = po_currency
            add_check(
                "Currency Matching", "PASS",
                f"Invoice currency was not printed; using {po_currency} from matched PO {po['PO_ID']} as the contractual currency.",
            )
            decision_notes.append(
                f"Invoice currency was not explicitly printed; {po_currency} was taken from matched PO {po['PO_ID']} for amount comparison."
            )
        else:
            review_reasons.append("PO currency could not be verified; PO amount comparison was skipped.")
            skip_po_amount_check = True
            add_check("Currency Matching", "REVIEW", "PO currency is missing from the matched PO record.")

        # CHECK 6: VENDOR APPROVAL
        if is_approved(po["Vendor_Approved"]):
            add_check("Vendor Approval", "PASS", "Vendor is approved.")
        else:
            rejection_reasons.append("Vendor is not approved.")
            add_check("Vendor Approval", "FAIL", "Vendor is not approved in the PO database.")

        # CHECK 7: VENDOR ID MATCHING
        invoice_vendor_id = normalize_text(invoice.get("Vendor ID"))
        po_vendor_id = normalize_text(po["Vendor_ID"])
        if invoice_vendor_id and po_vendor_id:
            if invoice_vendor_id == po_vendor_id:
                add_check(
                    "Vendor ID Matching", "PASS",
                    "Invoice vendor ID matches the PO vendor record.",
                )
            else:
                # OCR commonly confuses capital O with zero in alphanumeric IDs.
                ocr_invoice_id = invoice_vendor_id.replace("o", "0")
                ocr_po_id = po_vendor_id.replace("o", "0")
                if ocr_invoice_id == ocr_po_id:
                    review_reasons.append(
                        "Vendor ID may contain an OCR O/0 confusion; verify against the original invoice."
                    )
                    add_check(
                        "Vendor ID Matching", "REVIEW",
                        f"Possible OCR confusion: invoice '{invoice_vendor_id}' vs PO '{po_vendor_id}'. Human verification required.",
                    )
                else:
                    rejection_reasons.append("Invoice vendor ID does not match the PO vendor.")
                    add_check(
                        "Vendor ID Matching", "FAIL",
                        f"Invoice: {invoice_vendor_id}; PO: {po_vendor_id}.",
                    )
        else:
            review_reasons.append("Vendor ID could not be matched.")
            add_check("Vendor ID Matching", "REVIEW", "Invoice vendor ID or PO vendor ID is missing.")

        # CHECK 8: VENDOR NAME MATCHING
        invoice_vendor_name = normalize_text(invoice.get("Vendor Name"))
        po_vendor_name = normalize_text(po["Vendor_Name"])
        if invoice_vendor_name and po_vendor_name:
            if invoice_vendor_name == po_vendor_name:
                add_check("Vendor Name Matching", "PASS", "Invoice vendor name matches the PO record.")
            else:
                review_reasons.append("Vendor name differs from the PO record.")
                add_check(
                    "Vendor Name Matching", "REVIEW",
                    f"Invoice: {invoice_vendor_name}; PO: {po_vendor_name}.",
                )
        else:
            review_reasons.append("Vendor name could not be matched.")
            add_check("Vendor Name Matching", "REVIEW", "Invoice vendor name or PO vendor name is missing.")

        # CHECK 9: PO STATUS
        po_status = str(po["PO_Status"]).strip().lower()
        if po_status == "open":
            add_check("PO Status", "PASS", "Purchase order is open.")
        else:
            review_reasons.append("Purchase order is not open.")
            add_check("PO Status", "REVIEW", f"Current PO status: {po['PO_Status']}.")

        # CHECK 10: PO AMOUNT, TOLERANCE AND CUMULATIVE APPROVED SPEND
        if skip_po_amount_check:
            skip_detail = (
                "Not recalculated because this invoice has already been submitted; "
                "it must not be counted again against PO spend."
                if previous_submissions else
                "Not calculated because invoice and PO currencies could not be safely compared."
            )
            add_check("PO Amount and Tolerance", "SKIPPED", skip_detail)
        else:
            po_amount = to_number(po["PO_Amount"])
            tolerance = to_number(po["Tolerance_Percent"])
            if (
                po_amount is not None
                and tolerance is not None
                and invoice_total is not None
                and invoice_total > 0
            ):
                previously_approved = get_previously_approved_total(
                    str(po_number), exclude_history_id=exclude_history_id
                )
                cumulative_amount = previously_approved + invoice_total
                maximum_allowed = po_amount * (1 + tolerance / 100)
                remaining_allowed = maximum_allowed - previously_approved
                projected_remaining = maximum_allowed - cumulative_amount

                po_summary = {
                    "PO Amount": po_amount,
                    "Tolerance": tolerance,
                    "Previously Approved": previously_approved,
                    "Current Invoice": invoice_total,
                    "Cumulative Amount": cumulative_amount,
                    "Maximum Allowed": maximum_allowed,
                    "Remaining Allowed": remaining_allowed,
                    "Projected Remaining": projected_remaining,
                }

                if cumulative_amount <= maximum_allowed + 0.01:
                    add_check(
                        "PO Amount and Tolerance", "PASS",
                        f"Cumulative invoices: {money(cumulative_amount)}; "
                        f"maximum allowed: {money(maximum_allowed)}.",
                    )
                else:
                    review_reasons.append(
                        "Cumulative invoice amount exceeds the PO amount and permitted tolerance."
                    )
                    add_check(
                        "PO Amount and Tolerance", "REVIEW",
                        f"Cumulative amount: {money(cumulative_amount)}; "
                        f"maximum allowed: {money(maximum_allowed)}.",
                    )
            else:
                review_reasons.append("Cannot complete PO amount validation.")
                add_check(
                    "PO Amount and Tolerance", "REVIEW",
                    "PO amount, tolerance or invoice amount is invalid.",
                )

    # FINAL DECISION: a hard failure rejects; otherwise uncertainty needs review.
    rejection_reasons = unique_messages(rejection_reasons)
    review_reasons = unique_messages(review_reasons)
    decision_notes = unique_messages(decision_notes)

    if rejection_reasons:
        decision = "REJECTED"
        reasons = rejection_reasons + review_reasons + decision_notes
    elif review_reasons:
        decision = "NEEDS REVIEW"
        reasons = review_reasons + decision_notes
    else:
        decision = "APPROVED"
        reasons = ["All automated validation checks passed."] + decision_notes

    return {
        "decision": decision,
        "reason": " ".join(reasons),
        "checks": checks,
        "po_summary": po_summary,
    }


# ============================================================
# 8. APPLICATION SHELL + NAVIGATION
# ============================================================

init_database()

# The application is intentionally light-only. All workspace navigation lives in the sidebar.
st.session_state["ui_theme"] = "Light"

st.markdown(
    r"""
    <style>
    :root {
      color-scheme: light;
      --canvas:#F3F6FA;
      --sidebar:#E8EFF7;
      --surface:#FFFFFF;
      --surface-soft:#EDF2F8;
      --surface-hover:#E7EEF7;
      --ink:#23354D;
      --ink-soft:#344B66;
      --muted:#718096;
      --line:#D8E1EC;
      --line-soft:#E5EBF3;
      --accent:#4C78A8;
      --accent-hover:#416B9A;
      --accent-soft:#E3ECF7;
      --green:#2F6F50; --green-soft:#E8F3EC; --green-line:#C9E1D1;
      --amber:#805B19; --amber-soft:#FBF2DF; --amber-line:#E9D7AD;
      --red:#984B4B; --red-soft:#F8EAEA; --red-line:#E8CACA;
      --blue-soft:#E6EEF8; --blue-line:#CBD9E9;
      --radius-card:11px;
      --shadow-card:0 2px 8px rgba(35,53,77,.035);
    }
    html, body, [class*="css"] { font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background:var(--canvas) !important; color:var(--ink) !important;
    }
    /* Preserve Streamlit's sidebar toggle. Hide only the developer toolbar controls. */
    header[data-testid="stHeader"] { display:block !important; visibility:visible !important; height:2.85rem !important; background:transparent !important; }
    header[data-testid="stHeader"] [data-testid="stAppDeployButton"], header[data-testid="stHeader"] #MainMenu { display:none !important; }
    .block-container { max-width:1280px; padding-top:1.2rem !important; padding-bottom:3rem !important; }
    section[data-testid="stSidebar"], [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
      background:#EDF4FC !important; color:#263F5C !important; border-right:1px solid #D7E3F1 !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding:1.15rem .9rem 1.4rem !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] li { color:#344B66 !important; font-size:14px !important; }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#1E3B60 !important; }
    [data-testid="stSidebar"] hr { border-color:#D4E1EF !important; }
    .ii-brand { background:transparent; color:#344B66; display:flex; align-items:center; gap:11px; padding:4px 0 15px; margin-bottom:14px; border-bottom:1px solid #D4E1EF; }
    .ii-brand-mark { width:43px; height:43px; flex:0 0 43px; display:flex; align-items:center; justify-content:center; border-radius:13px; background:#DDEBFC; border:1px solid #C7DCF5; color:#315F98; font-size:22px; font-weight:850; }
    .ii-brand-name { color:#1E3B60; font-size:18px; line-height:1.15; font-weight:850; letter-spacing:-.35px; }
    .ii-brand-sub { color:#536D8A; font-size:10px; font-weight:800; letter-spacing:1.35px; margin-top:5px; }
    .ii-side-label { background:transparent; color:#526A86; font-size:11px; font-weight:850; letter-spacing:1.2px; text-transform:uppercase; margin:17px 0 8px; }
    .ii-side-status { display:inline-flex; align-items:center; gap:8px; padding:7px 11px; border:1px solid #CBE5D4; border-radius:999px; background:#EAF6EF; color:#216B47; font-size:12px; font-weight:800; margin-bottom:9px; }
    .ii-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#2E9862; }
    .ii-health { border:1px solid #D5E2F0; background:#F9FBFE; border-radius:12px; padding:9px 11px; }
    .ii-health-row { background:transparent; display:flex; justify-content:space-between; gap:8px; padding:6px 0; border-bottom:1px solid #E6EDF5; font-size:12px; color:#344B66; }
    .ii-health-row:last-child { border-bottom:0; }
    .ii-health-row b { color:#216B47; font-size:11px; }
    .ii-health-row b.warn { color:#805400; }
    .ii-side-nav div[data-testid="stButton"] button { min-height:43px !important; border-radius:10px !important; text-align:left !important; justify-content:flex-start !important; padding-left:13px !important; font-size:14px !important; font-weight:750 !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"] { background:#F9FBFE !important; color:#2E4968 !important; border:1px solid #D7E3F0 !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] { background:#DCEBFC !important; color:#244E80 !important; border:1px solid #B9D2F0 !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button * { color:inherit !important; -webkit-text-fill-color:currentColor !important; }
    .ii-side-help { border:1px solid #D5E2F0; background:#F8FBFF; border-radius:11px; padding:10px 11px; color:#344B66; font-size:13px; line-height:1.55; }
    .ii-side-footer { border-top:1px solid #D4E1EF; margin-top:16px; padding-top:12px; color:#526A86; font-size:11px; line-height:1.6; }

    /* Typography and consistent spacing */
    .ii-page-title { background:transparent; color:#1D3553; font-size:34px; line-height:1.12; font-weight:850; letter-spacing:-.9px; margin:0 0 6px; }
    .ii-page-desc { background:transparent; color:#52677F; font-size:16px; line-height:1.55; margin:0 0 20px; }
    .ii-section-title { background:transparent; color:#233F60; font-size:21px; line-height:1.25; font-weight:820; margin:17px 0 6px; }
    .ii-section-subtitle { background:transparent; color:#596F87; font-size:14px; line-height:1.5; margin:0 0 12px; }
    .stApp h1,.stApp h2,.stApp h3 { color:#1D3553 !important; letter-spacing:-.35px; }
    .stApp h1 { font-size:2rem !important; }
    .stApp h2 { font-size:1.55rem !important; }
    .stApp h3 { font-size:1.25rem !important; }
    .stApp p,.stApp label,.stApp li { color:#344B66; }
    .stApp p { font-size:15px; line-height:1.55; }
    .ii-muted { color:#596F87 !important; font-size:14px !important; line-height:1.55; }

    /* Cards and metrics */
    div[data-testid="stMetric"] { background:#FFFFFF !important; color:#1E334D !important; border:1px solid #DCE6F1 !important; border-radius:15px !important; padding:17px 18px !important; min-height:112px; box-shadow:0 3px 12px rgba(34,61,91,.045) !important; }
    div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *,div[data-testid="stMetric"] label,div[data-testid="stMetric"] label * { color:#52677F !important; opacity:1 !important; -webkit-text-fill-color:#52677F !important; font-size:14px !important; font-weight:750 !important; }
    div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] * { color:#1D3553 !important; opacity:1 !important; -webkit-text-fill-color:#1D3553 !important; font-size:31px !important; font-weight:850 !important; }
    .ii-card { background:#FFFFFF !important; color:#344B66 !important; border:1px solid #DCE6F1; border-radius:15px; padding:16px 18px; box-shadow:0 3px 12px rgba(34,61,91,.035); }
    .ii-attention { background:#FFF9EA !important; color:#513D18 !important; border:1px solid #EAD9AC; border-radius:15px; padding:16px 18px; }
    .ii-attention-title { color:#694B13; font-size:17px; font-weight:850; margin-bottom:6px; }
    .ii-banner { border-radius:15px; padding:17px 19px; margin:8px 0 18px; border:1px solid; }
    .ii-banner.approved { background:#EAF6EF; border-color:#CDE7D6; color:#205F40; }
    .ii-banner.review { background:#FFF5DF; border-color:#EED9A6; color:#76500C; }
    .ii-banner.rejected { background:#FFF0EF; border-color:#EFCBC8; color:#913B3B; }
    .ii-banner-head { display:flex; align-items:center; gap:10px; font-size:20px; font-weight:850; margin-bottom:5px; }
    .ii-banner-reason { font-size:14px; line-height:1.55; white-space:pre-wrap; color:inherit; }
    .ii-chip-row { display:flex; flex-wrap:wrap; gap:7px; margin:7px 0 13px; }
    .ii-chip { display:inline-flex; align-items:center; gap:6px; padding:5px 9px; border-radius:999px; border:1px solid #D6E3F2; background:#F1F6FD; color:#315477; font-size:12px; font-weight:750; }

    /* Consistent light controls: explicit background AND foreground, including placeholders. */
    div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea,
    div[data-testid="stNumberInput"] input, div[data-testid="stDateInput"] input {
      background:#FFFFFF !important; color:#203750 !important; -webkit-text-fill-color:#203750 !important;
      border:1px solid #C9D8E9 !important; border-radius:10px !important; font-size:15px !important;
    }
    div[data-testid="stTextInput"] input::placeholder, div[data-testid="stTextArea"] textarea::placeholder,
    div[data-testid="stNumberInput"] input::placeholder { color:#5B7088 !important; -webkit-text-fill-color:#5B7088 !important; opacity:1 !important; }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div { background:#FFFFFF !important; color:#203750 !important; border-color:#C9D8E9 !important; }
    div[data-testid="stSelectbox"] [role="option"],div[data-testid="stMultiSelect"] [role="option"] { background:#FFFFFF !important; color:#203750 !important; }
    div[data-testid="stCheckbox"] label,div[data-testid="stRadio"] label { color:#304761 !important; font-size:15px !important; }
    div[data-testid="stCheckbox"] label p,div[data-testid="stRadio"] label p { color:#304761 !important; }
    div[role="radiogroup"] { gap:10px !important; }
    div[role="radiogroup"] label { background:#FFFFFF !important; color:#304761 !important; border:1px solid #D3DFEC !important; border-radius:10px !important; padding:8px 12px !important; }
    div[data-testid="stFileUploader"] { background:#FFFFFF !important; color:#344B66 !important; border:1px solid #D6E2F0 !important; border-radius:14px !important; padding:12px !important; }
    div[data-testid="stFileUploaderDropzone"] { background:#F2F7FE !important; color:#304761 !important; border:1.5px dashed #9DB7D6 !important; border-radius:12px !important; }
    div[data-testid="stFileUploaderDropzone"] *,div[data-testid="stFileUploaderDropzoneInstructions"],div[data-testid="stFileUploaderDropzoneInstructions"] * { color:#344B66 !important; -webkit-text-fill-color:#344B66 !important; opacity:1 !important; }
    div[data-testid="stFileUploaderDropzone"] button { background:#E3EEFC !important; color:#244D80 !important; -webkit-text-fill-color:#244D80 !important; border:1px solid #BBD1EC !important; }
    div[data-testid="stFileUploaderDropzone"] button * { color:#244D80 !important; -webkit-text-fill-color:#244D80 !important; }
    div[data-testid="stAlert"] { background:#F1F6FD !important; border:1px solid #D5E2F0 !important; border-radius:12px !important; color:#2E4968 !important; }
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] li { color:#2E4968 !important; }
    div[data-testid="stStatusWidget"] { background:#FFFFFF !important; color:#304761 !important; border:1px solid #DCE6F1 !important; border-radius:13px !important; }
    div[data-testid="stForm"],div[data-testid="stExpander"] { background:#FFFFFF !important; color:#304761 !important; border:1px solid #DCE6F1 !important; border-radius:13px !important; }
    details[data-testid="stExpander"] summary,details[data-testid="stExpander"] summary * { color:#294867 !important; }
    .stButton > button,.stDownloadButton > button,.stFormSubmitButton > button {
      border-radius:10px !important; font-weight:800 !important; min-height:44px !important; font-size:15px !important;
      background:#FFFFFF !important; color:#2D4D70 !important; -webkit-text-fill-color:#2D4D70 !important;
      border:1px solid #CEDCEB !important; box-shadow:0 2px 6px rgba(31,54,86,.035) !important;
    }
    .stButton > button[kind="primary"],.stFormSubmitButton > button[kind="primary"] {
      background:#DCEBFC !important; color:#244E80 !important; -webkit-text-fill-color:#244E80 !important; border:1px solid #B7D0EE !important;
    }
    .stButton > button[kind="primary"] *, .stFormSubmitButton > button[kind="primary"] * { color:#244E80 !important; -webkit-text-fill-color:#244E80 !important; }
    .stButton > button:disabled { background:#F1F4F8 !important; color:#596B80 !important; -webkit-text-fill-color:#596B80 !important; opacity:1 !important; }
    div[class*="st-key-process_new_invoice"] button { min-height:58px !important; font-size:18px !important; border-radius:13px !important; }

    /* Light HTML tables shared by every page. */
    .ii-table-wrap { width:100%; overflow-x:auto; border:1px solid #D7E2EF; border-radius:13px; background:#FFFFFF; margin:7px 0 15px; box-shadow:0 2px 8px rgba(31,54,86,.025); }
    table.ii-table { width:100%; border-collapse:separate; border-spacing:0; background:#FFFFFF; color:#304761; font-size:14px; }
    .ii-table thead th { position:sticky; top:0; background:#EAF2FC; color:#29496D; text-align:left; font-size:13px; font-weight:850; padding:13px 12px; border-bottom:1px solid #D5E1EF; white-space:nowrap; }
    .ii-table tbody td { background:#FFFFFF; color:#304761; padding:12px; border-bottom:1px solid #E8EEF5; vertical-align:top; line-height:1.5; }
    .ii-table tbody tr:nth-child(even) td { background:#F7FAFE; color:#304761; }
    .ii-table tbody tr:last-child td { border-bottom:0; }
    .ii-table td.long-cell { min-width:250px; max-width:460px; white-space:normal; overflow-wrap:anywhere; }
    .ii-table td.nowrap { white-space:nowrap; }
    .ii-status { display:inline-flex; align-items:center; gap:6px; padding:4px 8px; border-radius:999px; font-size:12px; font-weight:850; white-space:nowrap; border:1px solid; }
    .ii-status.approved,.ii-status.yes,.ii-status.pass { background:#EAF6EF; color:#205F40; border-color:#C9E5D3; }
    .ii-status.review,.ii-status.pending { background:#FFF5DF; color:#76500C; border-color:#EED9A6; }
    .ii-status.rejected,.ii-status.no,.ii-status.fail { background:#FFF0EF; color:#913B3B; border-color:#EFCBC8; }
    .ii-status.neutral { background:#EEF4FB; color:#405C7D; border-color:#D8E4F1; }
    .ii-empty { background:#F5F9FE; color:#344B66; border:1px dashed #B9CDE3; border-radius:13px; padding:19px; font-size:14px; line-height:1.55; }

    /* Overview refinements: balanced cards, wrapped reasons and compact action panel. */
    .ii-attention-item { padding:11px 0; border-bottom:1px solid #EADFBF; color:#513D18; }
    .ii-attention-item:last-of-type { border-bottom:0; }
    .ii-attention-meta { display:flex; flex-wrap:wrap; align-items:center; gap:8px 13px; color:#513D18; font-size:14px; }
    .ii-attention-meta b { color:#493711; font-size:15px; }
    .ii-attention-meta span { color:#6D5425; }
    .ii-attention-reason { color:#604D28; font-size:13px; line-height:1.5; margin-top:5px; overflow-wrap:anywhere; white-space:normal; }
    .ii-process-card { min-height:190px; display:flex; flex-direction:column; justify-content:center; }
    .ii-process-icon { width:42px; height:42px; display:flex; align-items:center; justify-content:center; border-radius:12px; background:#E8F1FD; color:#315F98; font-size:25px; font-weight:800; margin-bottom:13px; }
    .ii-process-title { color:#1E3B60; font-size:19px; font-weight:850; margin-bottom:7px; }
    .ii-process-copy { color:#52677F; font-size:14px; line-height:1.55; }
    .ii-mini-note { color:#596F87; font-size:12px; line-height:1.5; padding:8px 2px; }
    .ii-decision-chart { background:#FFFFFF; color:#344B66; border:1px solid #DCE6F1; border-radius:14px; padding:17px 18px; }
    .ii-chart-row { margin:0 0 15px; }
    .ii-chart-row:last-child { margin-bottom:0; }
    .ii-chart-meta { background:transparent; display:flex; justify-content:space-between; gap:8px; color:#344B66; font-size:14px; font-weight:750; margin-bottom:7px; }
    .ii-chart-track { width:100%; height:13px; background:#EEF3F8; border-radius:999px; overflow:hidden; }
    .ii-chart-fill { height:100%; border-radius:999px; }
    .ii-chart-fill.approved { background:#83C59D; }
    .ii-chart-fill.review { background:#E9C36F; }
    .ii-chart-fill.rejected { background:#D98D8D; }
    .ii-muted-inline { color:#596F87; font-size:13px; }
    hr { border-color:#DCE6F1 !important; }
    footer { visibility:hidden; }
    @media (max-width:980px) { .ii-page-title { font-size:29px; } }
    @media (max-width:650px) { .block-container { padding-left:1rem !important; padding-right:1rem !important; } .ii-page-title { font-size:26px; } }

    /* Final UI polish: sharper hierarchy, consistent surfaces and responsive layout. */
    .block-container { max-width:1240px !important; padding-left:clamp(1rem,3vw,2.25rem) !important; padding-right:clamp(1rem,3vw,2.25rem) !important; }
    div[data-testid="stMetric"] { transition:transform .15s ease, box-shadow .15s ease; }
    div[data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:0 7px 20px rgba(34,61,91,.08) !important; }
    .ii-card, .ii-attention { box-shadow:0 4px 16px rgba(31,54,86,.045); }
    .ii-attention { border-left:4px solid #D5A640; }
    .ii-attention-title { font-size:18px !important; font-weight:850 !important; margin-bottom:5px; }
    .ii-process-card { border-color:#C9D9EC !important; background:linear-gradient(145deg,#FFFFFF 0%,#F4F8FE 100%) !important; }
    .ii-process-icon { box-shadow:inset 0 0 0 1px #D2E2F5; }
    .ii-step.running { box-shadow:0 0 0 2px rgba(155,188,226,.18); }
    .ii-table tbody tr:hover td { background:#EDF5FF !important; }
    .ii-table thead th:first-child { border-top-left-radius:12px; }
    .ii-table thead th:last-child { border-top-right-radius:12px; }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline:3px solid #8CB5E5 !important; outline-offset:2px !important; }
    @media (max-width:1100px) {
      .ii-page-title { font-size:30px; }
    }
    @media (max-width:760px) {
      .ii-page-title { font-size:26px; }
      div[data-testid="stMetric"] { padding:13px !important; min-height:96px; }
      div[data-testid="stMetricValue"] * { font-size:25px !important; }
    }
    /* Soft Light theme tokens applied consistently across all application pages. */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] { background:var(--canvas) !important; color:var(--ink) !important; }
    section[data-testid="stSidebar"], [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child { background:var(--sidebar) !important; color:var(--ink) !important; border-color:var(--line) !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] li { color:var(--ink-soft) !important; }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:var(--ink) !important; }
    [data-testid="stSidebar"] hr,.ii-brand,.ii-side-footer { border-color:var(--line) !important; }
    .ii-brand-mark { background:var(--accent-soft) !important; border-color:var(--blue-line) !important; color:var(--accent) !important; }
    .ii-brand-name,.ii-page-title,.ii-section-title,.ii-process-title { color:var(--ink) !important; }
    .ii-brand-sub,.ii-side-label,.ii-side-footer,.ii-page-desc,.ii-section-subtitle,.ii-muted,.ii-process-copy,.ii-mini-note { color:var(--muted) !important; }
    .ii-side-status { background:var(--green-soft) !important; color:var(--green) !important; border-color:var(--green-line) !important; }
    .ii-health,.ii-side-help { background:var(--surface-soft) !important; border-color:var(--line) !important; color:var(--ink-soft) !important; }
    .ii-health-row { color:var(--ink-soft) !important; border-color:var(--line-soft) !important; }
    .ii-health-row b { color:var(--green) !important; }
    .ii-health-row b.warn { color:var(--amber) !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"] { background:transparent !important; color:var(--ink-soft) !important; border-color:transparent !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"]:hover { background:var(--surface-soft) !important; border-color:var(--line) !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] { background:var(--accent-soft) !important; color:var(--ink) !important; border-color:var(--blue-line) !important; }
    .stApp h1,.stApp h2,.stApp h3 { color:var(--ink) !important; }
    .stApp p,.stApp label,.stApp li { color:var(--ink-soft); }
    div[data-testid="stMetric"] { background:var(--surface) !important; color:var(--ink) !important; border-color:var(--line) !important; border-radius:var(--radius-card) !important; box-shadow:var(--shadow-card) !important; }
    div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *,div[data-testid="stMetric"] label,div[data-testid="stMetric"] label * { color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; }
    div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] * { color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; }
    .ii-card,.ii-decision-chart,.ii-table-wrap { background:var(--surface) !important; color:var(--ink-soft) !important; border-color:var(--line) !important; border-radius:var(--radius-card) !important; box-shadow:var(--shadow-card) !important; }
    .ii-process-card { background:var(--surface-soft) !important; border-color:var(--line) !important; }
    .ii-process-icon,
    .ii-attention { background:var(--amber-soft) !important; color:var(--amber) !important; border-color:var(--amber-line) !important; }
    .ii-attention-title,.ii-attention-meta,.ii-attention-meta b,.ii-attention-meta span,.ii-attention-reason,.ii-attention-item { color:var(--amber) !important; }
    .ii-attention-item { border-color:var(--amber-line) !important; }
    .ii-banner.approved { background:var(--green-soft) !important; border-color:var(--green-line) !important; color:var(--green) !important; }
    .ii-banner.review { background:var(--amber-soft) !important; border-color:var(--amber-line) !important; color:var(--amber) !important; }
    .ii-banner.rejected { background:var(--red-soft) !important; border-color:var(--red-line) !important; color:var(--red) !important; }
    .ii-chip { background:var(--surface-soft) !important; color:var(--ink-soft) !important; border-color:var(--line) !important; }
    .ii-step,.ii-step.pending { background:var(--surface) !important; border-color:var(--line) !important; color:var(--ink-soft) !important; }
    .ii-step.running { background:var(--accent-soft) !important; border-color:#AFC4DD !important; }
    .ii-step.running
    .ii-step.done { background:var(--green-soft) !important; border-color:var(--green-line) !important; }
    .ii-step.done
    .ii-step.failed { background:var(--red-soft) !important; border-color:var(--red-line) !important; }
    .ii-step.failed
    .ii-step-status,.ii-muted-inline { color:var(--muted) !important; }
    .ii-chart-track { background:var(--surface-soft) !important; }
    .ii-chart-fill.approved { background:#83B99A !important; }
    .ii-chart-fill.review { background:#D8B86E !important; }
    .ii-chart-fill.rejected { background:#CE8B8B !important; }
    .ii-table-wrap { background:var(--surface-soft) !important; }
    table.ii-table { background:var(--surface) !important; color:var(--ink-soft) !important; }
    .ii-table thead th { background:#E6EDF6 !important; color:var(--ink) !important; border-color:var(--line) !important; }
    .ii-table tbody td { background:var(--surface) !important; color:var(--ink-soft) !important; border-color:var(--line-soft) !important; }
    .ii-table tbody tr:nth-child(even) td { background:#F4F7FB !important; }
    .ii-table tbody tr:hover td { background:#EAF1F8 !important; }
    .ii-status.approved,.ii-status.yes,.ii-status.pass { background:var(--green-soft) !important; color:var(--green) !important; border-color:var(--green-line) !important; }
    .ii-status.review,.ii-status.pending { background:var(--amber-soft) !important; color:var(--amber) !important; border-color:var(--amber-line) !important; }
    .ii-status.rejected,.ii-status.no,.ii-status.fail { background:var(--red-soft) !important; color:var(--red) !important; border-color:var(--red-line) !important; }
    .ii-status.neutral { background:var(--blue-soft) !important; color:var(--accent) !important; border-color:var(--blue-line) !important; }
    .ii-empty { background:var(--surface-soft) !important; color:var(--ink-soft) !important; border-color:var(--line) !important; }
    div[data-testid="stTextInput"] input,div[data-testid="stTextArea"] textarea,div[data-testid="stNumberInput"] input,div[data-testid="stDateInput"] input { background:var(--surface) !important; color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; border-color:var(--line) !important; border-radius:9px !important; }
    div[data-testid="stTextInput"] input::placeholder,div[data-testid="stTextArea"] textarea::placeholder,div[data-testid="stNumberInput"] input::placeholder { color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div { background:var(--surface) !important; color:var(--ink) !important; border-color:var(--line) !important; }
    div[data-testid="stSelectbox"] [role="option"],div[data-testid="stMultiSelect"] [role="option"] { background:var(--surface) !important; color:var(--ink) !important; }
    div[role="radiogroup"] label,div[data-testid="stFileUploader"],div[data-testid="stForm"],div[data-testid="stExpander"],div[data-testid="stStatusWidget"] { background:var(--surface) !important; color:var(--ink-soft) !important; border-color:var(--line) !important; }
    div[data-testid="stFileUploaderDropzone"] { background:var(--surface-soft) !important; color:var(--ink-soft) !important; border-color:#B7C7D9 !important; }
    div[data-testid="stFileUploaderDropzone"] *,div[data-testid="stFileUploaderDropzoneInstructions"],div[data-testid="stFileUploaderDropzoneInstructions"] * { color:var(--ink-soft) !important; -webkit-text-fill-color:var(--ink-soft) !important; }
    div[data-testid="stFileUploaderDropzone"] button { background:var(--accent-soft) !important; color:var(--ink) !important; border-color:var(--blue-line) !important; }
    div[data-testid="stAlert"] { background:var(--surface-soft) !important; color:var(--ink-soft) !important; border-color:var(--line) !important; }
    .stButton > button,.stDownloadButton > button,.stFormSubmitButton > button { background:var(--surface-soft) !important; color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; border-color:var(--line) !important; border-radius:9px !important; box-shadow:none !important; }
    .stButton > button:hover,.stDownloadButton > button:hover,.stFormSubmitButton > button:hover { background:var(--surface-hover) !important; border-color:#BDCAD9 !important; }
    .stButton > button[kind="primary"],.stFormSubmitButton > button[kind="primary"] { background:var(--accent) !important; color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; border-color:var(--accent) !important; }
    .stButton > button[kind="primary"] *, .stFormSubmitButton > button[kind="primary"] * { color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; }
    .stButton > button[kind="primary"]:hover,.stFormSubmitButton > button[kind="primary"]:hover { background:var(--accent-hover) !important; border-color:var(--accent-hover) !important; }
    .stButton > button:disabled { background:var(--surface-soft) !important; color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] { background:var(--accent-soft) !important; color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; border-color:var(--blue-line) !important; }
    div[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] * { color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; }
    input:focus,textarea:focus,[data-baseweb="select"] > div:focus-within { border-color:var(--accent) !important; box-shadow:0 0 0 2px rgba(76,120,168,.16) !important; }
    hr { border-color:var(--line) !important; }
    @media (max-width:760px) { .ii-card { padding:13px 14px !important; } }

    /* One expandable, explainable vertical workflow trace. */
    .ii-timeline-eyebrow { color:#607C9D; font-size:12px; font-weight:850; letter-spacing:.11em; margin:1px 0 7px; }
    .ii-timeline-outcome { color:#71849B; font-size:13px; font-weight:650; margin:0 0 15px; }
    .ii-timeline-outcome.failed { color:#9A4545; }
    .ii-timeline { background:#FFFFFF; border:1px solid #D8E1EC; border-radius:12px; padding:18px 22px 8px; box-shadow:0 3px 12px rgba(35,53,77,.035); }
    .ii-timeline-step { position:relative; border:0; margin:0; padding:0; background:transparent; }
    .ii-timeline-step:not(:last-child):before { content:""; position:absolute; z-index:0; left:16px; top:34px; bottom:-1px; width:2px; background:#D9E4EF; }
    .ii-timeline-step.done:not(:last-child):before { background:#92E7C7; }
    .ii-timeline-summary { position:relative; z-index:1; display:flex; align-items:center; gap:13px; min-height:58px; padding:7px 2px; list-style:none; cursor:pointer; outline:none; }
    .ii-timeline-summary::-webkit-details-marker { display:none; }
    .ii-timeline-marker { flex:0 0 34px; width:34px; height:34px; display:flex; align-items:center; justify-content:center; border-radius:50%; background:#EAF0F7; border:1px solid #D8E1EC; color:#6E829B; font-size:15px; font-weight:850; }
    .ii-timeline-step.done .ii-timeline-marker { background:#079B72; border-color:#079B72; color:#FFFFFF; font-size:20px; }
    .ii-timeline-step.running .ii-timeline-marker { background:#DCEBFC; border:2px solid #4C78A8; color:#315F91; }
    .ii-timeline-step.failed .ii-timeline-marker { background:#FBE4E1; border-color:#E7B9B4; color:#9B4141; }
    .ii-timeline-step.review .ii-timeline-marker { background:#FFF3D8; border-color:#EED9A6; color:#8B641B; }
    .ii-timeline-main { display:flex; flex:1 1 auto; min-width:0; flex-direction:column; gap:3px; }
    .ii-timeline-title { color:#23354D; font-size:15px; line-height:1.35; font-weight:800; }
    .ii-timeline-hint { color:#71849B; font-size:13px; line-height:1.4; }
    .ii-timeline-time { flex:0 0 auto; color:#91A5BD; font-size:12px; font-weight:750; font-variant-numeric:tabular-nums; }
    .ii-timeline-state-label { flex:0 0 auto; color:#71849B; font-size:11px; font-weight:750; }
    .ii-timeline-state-label.done { color:#21805D; }
    .ii-timeline-state-label.running { color:#315F91; }
    .ii-timeline-state-label.review { color:#8B641B; }
    .ii-timeline-state-label.failed { color:#9B4141; }
    .ii-timeline-chevron { flex:0 0 auto; color:#91A7C0; font-size:22px; line-height:1; transition:transform .2s ease; }
    .ii-timeline-step[open] .ii-timeline-chevron { transform:rotate(90deg); }
    .ii-timeline-step.running .ii-timeline-title { color:#315F91; }
    .ii-timeline-step.failed .ii-timeline-title { color:#9B4141; }
    .ii-timeline-panel { margin:0 0 13px 47px; padding:13px 15px; border:1px solid #E0E8F1; border-radius:10px; background:#F7FAFE; color:#344B66; animation:iiReveal .18s ease-out; }
    @keyframes iiReveal { from { opacity:0; transform:translateY(-4px); } to { opacity:1; transform:translateY(0); } }
    .ii-detail-muted { color:#71849B; font-size:13px; line-height:1.5; padding:4px 0; }
    .ii-detail-table-wrap { width:100%; overflow-x:auto; margin:4px 0 10px; }
    .ii-detail-table { width:100%; border-collapse:collapse; font-size:13px; color:#344B66; }
    .ii-detail-table th { text-align:left; padding:8px 9px; background:#EAF2FC; color:#29496D; font-weight:800; border-bottom:1px solid #D5E1EF; white-space:nowrap; }
    .ii-detail-table td { padding:8px 9px; border-bottom:1px solid #E4EBF3; vertical-align:top; overflow-wrap:anywhere; }
    .ii-detail-table tr:last-child td { border-bottom:0; }
    .ii-detail-checks { display:flex; flex-direction:column; gap:8px; margin-top:8px; }
    .ii-detail-check { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; padding:9px 10px; background:#FFFFFF; border:1px solid #E1E9F2; border-radius:8px; }
    .ii-detail-check b { color:#23354D; font-size:13px; }
    .ii-detail-badge { flex:0 0 auto; border-radius:999px; padding:3px 8px; font-size:11px; font-weight:850; border:1px solid; }
    .ii-detail-badge.pass { background:#EAF6EF; color:#205F40; border-color:#C9E5D3; }
    .ii-detail-badge.fail { background:#FFF0EF; color:#913B3B; border-color:#EFCBC8; }
    .ii-detail-badge.review { background:#FFF5DF; color:#76500C; border-color:#EED9A6; }
    .ii-detail-badge.neutral { background:#EEF4FB; color:#405C7D; border-color:#D8E4F1; }
    @media (max-width:700px) {
      .ii-timeline { padding:14px 12px 5px; }
      .ii-timeline-summary { gap:9px; min-height:58px; }
      .ii-timeline-marker { flex-basis:30px; width:30px; height:30px; }
      .ii-timeline-step:not(:last-child):before { left:14px; top:32px; }
      .ii-timeline-title { font-size:14px; }
      .ii-timeline-hint { font-size:12px; }
      .ii-timeline-panel { margin-left:39px; padding:10px; }
      .ii-timeline-time { font-size:11px; }
      .ii-timeline-state-label { display:none; }
    }
    
    /* Contrast and legibility refinements for the soft-light theme. */
    html, body, [data-testid="stAppViewContainer"], .stApp {
      color: #23354D !important;
      font-size: 15px !important;
    }
    .stApp p, .stApp li, .stApp label, .stApp [data-testid="stCaptionContainer"] {
      color: #344B66 !important;
      font-size: 14px !important;
      line-height: 1.5 !important;
    }
    .stApp [data-testid="stCaptionContainer"] {
      color: #526780 !important;
    }
    .stApp small, .stApp .small, .stApp [data-testid="stMarkdownContainer"] small {
      color: #526780 !important;
      font-size: 13px !important;
      line-height: 1.45 !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
      color: #23354D !important;
      line-height: 1.25 !important;
    }
    /* Disabled action buttons remain visible and clearly unavailable. */
    div[class*="st-key-run_invoice_processing"] button:disabled,
    div[class*="st-key-sidebar_restart_demo"] button:disabled {
      background: #FBE8E8 !important;
      border: 1px solid #DFA5A5 !important;
      color: #963F48 !important;
      -webkit-text-fill-color: #963F48 !important;
      opacity: 1 !important;
      cursor: not-allowed !important;
      box-shadow: none !important;
    }
    div[class*="st-key-run_invoice_processing"] button:disabled *,
    div[class*="st-key-sidebar_restart_demo"] button:disabled * {
      color: #963F48 !important;
      -webkit-text-fill-color: #963F48 !important;
      opacity: 1 !important;
    }
    div[class*="st-key-run_invoice_processing"] button:disabled:hover,
    div[class*="st-key-sidebar_restart_demo"] button:disabled:hover {
      background: #FBE8E8 !important;
      border-color: #DFA5A5 !important;
    }
    /* Keep secondary information readable without making the interface harsh. */
    .ii-section-subtitle, .ii-timeline-outcome, .ii-side-help,
    .ii-brand-sub, .ii-side-label, .ii-side-status {
      color: #526780 !important;
    }
    .ii-timeline-summary, .ii-timeline-detail, .ii-table-wrap,
    .ii-health, .ii-empty {
      color: #344B66 !important;
    }
    .ii-timeline-eyebrow {
      color: #4D6F95 !important;
      font-size: 13px !important;
    }

    
    /* Balanced typography: readable at normal viewing distance, without oversized UI. */
    .stApp, .stApp p, .stApp li, .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"] {
      font-size: 14px !important;
      line-height: 1.5 !important;
    }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
      font-size: 13.5px !important;
      line-height: 1.45 !important;
      color: #526780 !important;
    }
    .ii-page-desc { font-size: 15px !important; }
    .ii-section-title { font-size: 20px !important; }
    .ii-section-subtitle { font-size: 14px !important; }
    .ii-side-label { font-size: 12px !important; }
    .ii-brand-sub, .ii-side-footer { font-size: 12px !important; }
    .ii-health-row, .ii-health-row b { font-size: 13px !important; }
    .ii-timeline-title { font-size: 15px !important; }
    .ii-timeline-hint { font-size: 13.5px !important; }
    .ii-timeline-time { font-size: 13px !important; color: #526780 !important; }
    .ii-timeline-state-label { font-size: 12px !important; }
    .ii-detail-muted { font-size: 13.5px !important; color: #526780 !important; }
    .ii-detail-table { font-size: 13.5px !important; }
    .ii-detail-table th, .ii-detail-table td { font-size: 13.5px !important; line-height: 1.45 !important; }
    .ii-detail-check b { font-size: 14px !important; }
    .ii-detail-badge, .ii-status-badge { font-size: 12px !important; }
    .ii-mini-note, .ii-muted-inline, .ii-attention-reason { font-size: 13px !important; }
    .ii-side-help { font-size: 13.5px !important; line-height: 1.5 !important; }
    @media (max-width:760px) {
      .ii-timeline-title { font-size: 14.5px !important; }
      .ii-timeline-hint { font-size: 13px !important; }
      .ii-timeline-time { font-size: 12.5px !important; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar: the single navigation system and one workspace status badge.
ai_module_status = "Python client installed" if AI_IMPORT_ERROR is None else "Python client missing"
ocr_engine_status = "Ready" if TESSERACT_EXE else "Not detected"
database_status = "Ready" if DB_PATH.exists() else "Initializing"

st.sidebar.markdown(
    """
    <div class="ii-brand">
      <div class="ii-brand-mark">▣</div>
      <div><div class="ii-brand-name">Invoice Intelligence</div><div class="ii-brand-sub">FINANCE OPERATIONS</div></div>
    </div>
    <div class="ii-side-status"><span class="ii-dot"></span>Workspace ready</div>
    <div class="ii-side-label">Workspace</div>
    """,
    unsafe_allow_html=True,
)

page_options = [
    ("Overview", "⌂  Overview"),
    ("Process Invoice", "＋  Process Invoice"),
    ("Invoice History", "▤  Invoice History"),
    ("Manual Review", "✓  Manual Review"),
    ("Purchase Orders", "▦  Purchase Orders"),
    ("Reports", "▥  Reports & Analytics"),
]
if "workspace_navigation" not in st.session_state:
    st.session_state["workspace_navigation"] = "Overview"
active_page = st.session_state.get("workspace_navigation", "Overview")

for page_name, nav_label in page_options:
    if st.sidebar.button(
        nav_label,
        key=f"sidenav_{page_name.lower().replace(' ', '_')}",
        type="primary" if active_page == page_name else "secondary",
        use_container_width=True,
    ):
        st.session_state["workspace_navigation"] = page_name
        st.rerun()

st.sidebar.markdown('<div class="ii-side-label">System health</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    f"""
    <div class="ii-health">
      <div class="ii-health-row"><span>PDF reader</span><b>Ready</b></div>
      <div class="ii-health-row"><span>OCR engine</span><b class="{' ' if TESSERACT_EXE else 'warn'}">{html_lib.escape(ocr_engine_status)}</b></div>
      <div class="ii-health-row"><span>AI Python client</span><b class="{' ' if AI_IMPORT_ERROR is None else 'warn'}">{html_lib.escape(ai_module_status)}</b></div>
      <div class="ii-health-row"><span>SQLite history</span><b>{html_lib.escape(database_status)}</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)
with st.sidebar.expander("About this workflow", expanded=False):
    st.markdown(
        """<div class="ii-side-help"><b>AI reads the document; rules make the financial decision.</b><br>
        The application extracts invoice data, validates it against vendor and purchase-order records,
        checks duplicates and arithmetic, then records an explainable outcome. AI assists with reading;
        it does not decide whether an invoice is payable.</div>""",
        unsafe_allow_html=True,
    )
    st.caption("Local AI extraction requires the Ollama service to be running on the same machine as the application.")

with st.sidebar.expander("Demo controls", expanded=False):
    st.markdown("**Prepare a clean demonstration**")
    st.caption("This permanently clears invoice-history rows and review actions from this database. It does not remove the PO dataset or project files.")
    confirm_reset = st.checkbox("I understand — clear demo history", key="confirm_sidebar_demo_reset")
    if st.button("↻  Restart demo", key="sidebar_restart_demo", type="primary", disabled=not confirm_reset, use_container_width=True):
        clear_invoice_history()
        for key in [
            "last_validation", "last_invoice_data", "last_extracted_text", "last_extraction_methods",
            "last_extraction_metadata", "processing_error", "file_signature", "last_history_id",
            "last_vendor_resolution_note", "process_stage", "process_state", "process_failed_stage",
            "uploaded_pdf_bytes", "uploaded_pdf_name", "invoice_pdf_uploader",
        ]:
            st.session_state.pop(key, None)
        st.session_state["workspace_navigation"] = "Overview"
        st.rerun()

st.sidebar.markdown(
    '<div class="ii-side-footer"><b>PROCESSING COMPONENTS</b><br>PDF text · Tesseract OCR · Conditional Ollama · SQLite audit history<br><br>Cloud deployments need a separately hosted AI service; local Ollama is not bundled with Streamlit Community Cloud.</div>',
    unsafe_allow_html=True,
)

# One page title per page. No second navigation bar, no repeated brand header, no eyebrow.
page_content = {
    "Overview": ("Overview", "Monitor invoice activity, open reviews and procurement reference data."),
    "Process Invoice": ("Process invoice", "Upload a supplier invoice and follow each processing stage."),
    "Invoice History": ("Invoice history", "Search submissions and inspect recorded decisions."),
    "Manual Review": ("Manual review", "Resolve open questions and record an auditable human decision."),
    "Purchase Orders": ("Purchase orders", "Browse the vendor and PO reference data used during validation."),
    "Reports": ("Reports & analytics", "Review processing outcomes and export operational records."),
}
page_title, page_description = page_content[active_page]
st.markdown(f'<div class="ii-page-title">{html_lib.escape(page_title)}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="ii-page-desc">{html_lib.escape(page_description)}</div>', unsafe_allow_html=True)

# Reusable presentation functions. These format data only; they do not modify validation results.
def _is_missing_display(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _status_html(value, column_name=""):
    raw = str(value).strip()
    upper = raw.upper()
    col = column_name.strip().lower()
    icon = "•"
    css = "neutral"
    label = raw
    if col in {"vendor approved", "approved vendor", "vendor_approved"} or upper in {"YES", "NO", "TRUE", "FALSE"}:
        yes = upper in {"YES", "TRUE", "1", "APPROVED"}
        css = "yes" if yes else "no"
        icon = "✓" if yes else "✕"
        label = "Yes" if yes else "No"
    elif upper in {"APPROVED", "HUMAN_APPROVED_AFTER_REVIEW", "HUMAN APPROVED"}:
        css, icon = "approved", "✓"
        label = "Human approved" if upper in {"HUMAN_APPROVED_AFTER_REVIEW", "HUMAN APPROVED"} else "Approved"
    elif "REVIEW" in upper or "ESCALAT" in upper or "PENDING" in upper or "ON HOLD" in upper:
        css, icon = "review", "!"
        label = raw.replace("NEEDS REVIEW", "Needs review").replace("ESCALATED", "Escalated")
    elif "REJECT" in upper or upper == "FAIL":
        css, icon = "rejected", "✕"
        label = raw.title() if upper == "REJECTED" else raw
    elif upper in {"PASS", "YES"}:
        css, icon = "pass", "✓"
    return f'<span class="ii-status {css}"><span aria-hidden="true">{icon}</span>{html_lib.escape(label)}</span>'


def show_light_table(data, *, key=None, height=None, hide_index=True, column_config=None):
    """Accessible HTML data table with fixed light colors, row wrapping and status badges."""
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if frame.empty:
        st.markdown('<div class="ii-empty">No records to display yet.</div>', unsafe_allow_html=True)
        return

    aliases = {
        "id": "Record ID", "history_id": "History ID", "vendor_name": "Vendor",
        "vendor_id": "Vendor ID", "invoice_number": "Invoice number", "invoice_date": "Invoice date",
        "po_number": "PO number", "po_id": "PO number", "po_amount": "PO amount",
        "tolerance_percent": "Tolerance", "po_status": "Status", "vendor_approved": "Vendor approved",
        "invoice_total": "Invoice total", "gst": "GST / tax", "created_at": "Submitted",
        "reviewer_reason": "Reviewer reason", "decision": "Decision", "action": "Reviewer action",
        "reason": "Reason / findings", "validation check": "Validation check", "details": "Details",
    }
    renamed = []
    for col in frame.columns:
        key_lower = str(col).strip().lower()
        renamed.append(aliases.get(key_lower, str(col).replace("_", " ").strip().title()))
    frame.columns = renamed

    html_rows = []
    for row_index, row in frame.iterrows():
        cells = []
        for col, value in row.items():
            if _is_missing_display(value):
                display = "—"
            elif col in {"Decision", "Status", "Reviewer action", "Assessment", "Validation status", "Vendor approved"}:
                display = _status_html(value, col)
            elif col in {"PO amount", "Previously approved", "Remaining allowable", "Amount", "Invoice total"} and isinstance(value, (int, float)):
                display = html_lib.escape(format_inr(value))
            elif col == "Tolerance" and isinstance(value, (int, float)):
                display = html_lib.escape(f"{value:g}%")
            else:
                display = html_lib.escape(str(value))
            col_class = "long-cell" if any(token in col.lower() for token in ["reason", "details", "description", "assessment"]) else ""
            if col in {"Record ID", "History ID"}:
                col_class += " nowrap"
            cells.append(f'<td class="{col_class.strip()}">{display}</td>')
        row_class = "even" if row_index % 2 == 0 else "odd"
        html_rows.append(f'<tr class="{row_class}">{"".join(cells)}</tr>')

    header = "".join(f"<th scope='col'>{html_lib.escape(str(col))}</th>" for col in frame.columns)
    html_table = (
        '<div class="ii-table-wrap"><table class="ii-table"><thead><tr>' + header +
        '</tr></thead><tbody>' + "".join(html_rows) + '</tbody></table></div>'
    )
    st.markdown(html_table, unsafe_allow_html=True)


def render_process_workflow(completed=0, decision=None, state="pending", failed_stage=None):
    """Render one expandable vertical trace using only data produced by this run."""
    steps = [
        ("Receive document", "PDF receipt and file validation"),
        ("Read invoice", "Read invoice content and extracted fields"),
        ("Validate fields and arithmetic", "Required fields and tax arithmetic"),
        ("Verify vendor", "Vendor identity and approval checks"),
        ("Check for duplicates", "Exact and near-duplicate checks"),
        ("Match purchase order", "Invoice-to-PO reference and vendor match"),
        ("3-way match: PO balance and goods received", "PO balance, tolerance and goods-received evidence"),
        ("Decide and route", "Recorded decision and review routing"),
    ]
    invoice = st.session_state.get("last_invoice_data") or {}
    metadata = st.session_state.get("last_extraction_metadata") or {}
    validation = st.session_state.get("last_validation") or {}
    checks = validation.get("checks") or []
    timings = st.session_state.get("process_step_durations") or {}
    file_name = st.session_state.get("uploaded_pdf_name") or ""
    file_bytes = st.session_state.get("uploaded_pdf_bytes") or b""
    line_items = metadata.get("line_items") or []
    po_summary = validation.get("po_summary") or {}
    po_number = invoice.get("PO Number") or invoice.get("po_number")
    currency = str(invoice.get("Currency") or invoice.get("currency") or "INR")

    def esc(value):
        if value is None or value == "":
            return "Not available in the extracted data"
        return html_lib.escape(str(value))

    def money(value):
        if value is None or value == "":
            return "Not available"
        try:
            return html_lib.escape(format_inr(value, currency))
        except Exception:
            return esc(value)

    def check_rows(*terms):
        matched = []
        for item in checks:
            name = str(item.get("Validation Check", ""))
            if any(term in name.lower() for term in terms):
                matched.append(item)
        if not matched:
            return '<div class="ii-detail-muted">No corresponding validation result is available yet.</div>'
        html = '<div class="ii-detail-checks">'
        for item in matched:
            status_text = str(item.get("Status", "NOT RECORDED")).upper()
            cls = "pass" if status_text == "PASS" else "fail" if status_text == "FAIL" else "review" if status_text in {"REVIEW", "SKIPPED"} else "neutral"
            html += (
                '<div class="ii-detail-check"><div><b>' + esc(item.get("Validation Check")) + '</b>'
                '<div class="ii-detail-muted">' + esc(item.get("Details")) + '</div></div>'
                '<span class="ii-detail-badge ' + cls + '">' + esc(status_text) + '</span></div>'
            )
        return html + '</div>'

    def detail_table(rows, headers=("Field", "Value")):
        if not rows:
            return '<div class="ii-detail-muted">No details were returned for this stage.</div>'
        out = '<div class="ii-detail-table-wrap"><table class="ii-detail-table"><thead><tr>'
        out += ''.join('<th>' + esc(h) + '</th>' for h in headers) + '</tr></thead><tbody>'
        for row in rows:
            out += '<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in row) + '</tr>'
        return out + '</tbody></table></div>'

    # Stage 1: file receipt and validation
    file_valid = bool(file_bytes.startswith(b"%PDF-")) if file_bytes else False
    stage_details = []
    stage_details.append(detail_table([
        ("Uploaded filename", file_name or "No file selected"),
        ("File size", f"{len(file_bytes):,} bytes" if file_bytes else "Not available"),
        ("PDF signature validation", "Valid PDF header detected" if file_valid else "Not yet validated / invalid PDF"),
        ("Receipt state", "Accepted by uploader" if file_bytes else "Awaiting upload"),
    ]))

    # Stage 2: extracted fields and line items
    field_rows = []
    for key, label in [
        ("Invoice Number", "Invoice number"), ("Vendor Name", "Vendor name"),
        ("Vendor ID", "Vendor ID"), ("Invoice Date", "Invoice date"),
        ("PO Number", "PO number"), ("Subtotal", "Amount before tax"),
        ("GST", "Tax amount"), ("Total Amount", "Total amount"),
        ("Currency", "Currency"), ("Tax ID", "Tax ID"),
        ("Payment Account", "Pay-to account"),
    ]:
        val = invoice.get(key)
        if val not in (None, ""):
            if key in {"Subtotal", "GST", "Total Amount"}:
                val = money(val)
            field_rows.append((label, val))
    stage2 = detail_table(field_rows)
    if line_items:
        line_rows = []
        for i, item in enumerate(line_items, 1):
            line_rows.append((i, item.get("item_code") or "", item.get("description") or "Not extracted", item.get("quantity"), item.get("unit") or "", money(item.get("unit_price")), money(item.get("amount"))))
        stage2 += detail_table(line_rows, ("#", "Item code", "Description", "Qty", "Unit", "Unit price", "Line amount"))
    else:
        stage2 += '<div class="ii-detail-muted">No line items were returned by the extractor.</div>'
    stage_details.append(stage2)

    # Stage 3: field completeness and arithmetic checks
    arithmetic_rows = []
    for item in checks:
        n = str(item.get("Validation Check", "")).lower()
        if any(t in n for t in ("required fields", "tax calculation", "arithmetic", "invoice date")):
            arithmetic_rows.append(item)
    subtotal = invoice.get("Subtotal")
    tax = invoice.get("GST")
    total = invoice.get("Total Amount")
    calc_rows = [("Amount before tax", money(subtotal)), ("Tax amount", money(tax)), ("Extracted invoice total", money(total))]
    try:
        if subtotal not in (None, "") and tax not in (None, ""):
            calc_rows.append(("Subtotal + tax", money(float(to_number(subtotal)) + float(to_number(tax)))))
    except Exception:
        pass
    stage3 = detail_table(calc_rows) + check_rows("required fields", "tax calculation", "arithmetic", "invoice date")
    if arithmetic_rows:
        stage_details.append(stage3)
    else:
        stage_details.append(stage3)

    # Stage 4: vendor checks and resolution
    vendor_note = st.session_state.get("last_vendor_resolution_note")
    stage_details.append(
        detail_table([
            ("Invoice vendor", invoice.get("Vendor Name")),
            ("Invoice vendor ID", invoice.get("Vendor ID")),
            ("Vendor resolution", vendor_note or "No separate vendor resolution note recorded"),
            ("Tax ID", invoice.get("Tax ID") or invoice.get("GSTIN") or "Not extracted"),
            ("Pay-to account", invoice.get("Payment Account") or invoice.get("Bank Account") or "Not extracted"),
        ]) + check_rows("vendor approval", "vendor id matching", "vendor name matching", "currency matching")
    )

    # Stage 5: duplicate detection
    stage_details.append(check_rows("duplicate"))

    # Stage 6: purchase-order reference and vendor match
    po_rows = [("Invoice PO number", po_number or "Not extracted")]
    if po_number and not purchase_orders.empty:
        try:
            po_match = purchase_orders[purchase_orders["PO_ID"].astype(str).str.strip().str.upper() == str(po_number).strip().upper()]
            if not po_match.empty:
                po = po_match.iloc[0]
                for col, label in [("PO_ID", "Matched PO"), ("Vendor_ID", "PO vendor ID"), ("Vendor_Name", "PO vendor name"), ("PO_Amount", "PO amount"), ("PO_Status", "PO status")]:
                    if col in po.index:
                        val = money(po[col]) if col == "PO_Amount" else po[col]
                        po_rows.append((label, val))
        except Exception:
            pass
    stage_details.append(detail_table(po_rows) + check_rows("po matching", "vendor id matching", "vendor name matching", "po status"))

    # Stage 7: amount balance and goods-received checks (only show available source fields)
    balance_rows = []
    for key, label in [
        ("PO Amount", "Original PO amount"), ("Previously Approved", "Previously approved invoices"),
        ("Current Invoice", "Current invoice"), ("Cumulative Amount", "Cumulative invoice amount"),
        ("Maximum Allowed", "Maximum allowed including tolerance"),
        ("Remaining Allowed", "Remaining PO allowance"), ("Projected Remaining", "Projected remaining after approval"),
        ("Tolerance", "Configured tolerance (%)"),
    ]:
        if key in po_summary:
            balance_rows.append((label, money(po_summary[key]) if key != "Tolerance" else f"{po_summary[key]}%"))
    goods_cols = [c for c in purchase_orders.columns if any(t in c.lower() for t in ("received", "grn", "delivered", "receipt", "quantity"))]
    if po_number and goods_cols:
        try:
            po_match = purchase_orders[purchase_orders["PO_ID"].astype(str).str.strip().str.upper() == str(po_number).strip().upper()]
            if not po_match.empty:
                for col in goods_cols:
                    balance_rows.append((f"{col} (PO source)", po_match.iloc[0][col]))
        except Exception:
            pass
    stage_details.append(detail_table(balance_rows) + check_rows("po amount", "tolerance", "balance", "goods received", "3-way", "three-way"))

    # Stage 8: recorded decision and routing
    decision_text = validation.get("decision") or decision or "Not decided yet"
    final_rows = [
        ("Final decision", decision_text),
        ("Decision explanation", validation.get("reason") or "No decision has been recorded yet"),
        ("History record ID", st.session_state.get("last_history_id") or "Not saved yet"),
        ("Review routing", "Manual Review queue" if decision_text == "NEEDS REVIEW" else "No manual review routing recorded"),
    ]
    stage_details.append(detail_table(final_rows))

    def timing_label(key):
        value = timings.get(key)
        if value is None:
            return ""
        return f"{value/1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"

    # Overall execution markers follow real milestones. Rule-level results are
    # classified from the validator's returned checks, not inferred as passes.
    milestone_done = {0: 0, 1: 1, 2: 2, 3: 2, 4: 7, 5: 8}.get(int(completed or 0), 0)
    if state == "done":
        milestone_done = 8
    elif state == "failed":
        milestone_done = min(milestone_done, 7)
    elif state == "pending":
        milestone_done = 0

    def check_state(terms):
        found = [c for c in checks if any(t in str(c.get("Validation Check", "")).lower() for t in terms)]
        if not found:
            return None
        statuses = {str(c.get("Status", "")).upper() for c in found}
        if "FAIL" in statuses:
            return "failed"
        if "REVIEW" in statuses or "SKIPPED" in statuses:
            return "review"
        if statuses and statuses <= {"PASS", "NOT USED"}:
            return "done"
        return None

    rule_terms = [None, None, ("required fields", "tax calculation", "arithmetic"), ("vendor approval", "vendor id matching", "vendor name matching"), ("duplicate",), ("po matching",), ("po amount", "tolerance", "goods received", "3-way", "three-way"), None]
    duration_keys = ["receive", ("read", "fields"), "validation", "vendor", None, None, None, "save"]
    html = (
        '<div class="ii-section-title" style="margin-top:20px">Invoice processing trace</div>'
        '<div class="ii-section-subtitle">Expand a stage to inspect the actual extraction and validation evidence.</div>'
        '<div class="ii-timeline-eyebrow">WHAT THE PROCESS DID</div>'
    )
    if state == "done":
        html += '<div class="ii-timeline-outcome">Processing complete · ' + esc(decision_text) + '</div>'
    elif state == "failed":
        html += '<div class="ii-timeline-outcome failed">Processing stopped · inspect the error below</div>'
    else:
        html += '<div class="ii-timeline-outcome">Stages reflect the current processing run. Expand a completed stage to inspect its source data and checks.</div>'
    html += '<div class="ii-timeline">'
    for i, ((title, hint), detail) in enumerate(zip(steps, stage_details)):
        if state == "failed" and i == min(int(failed_stage or 0), 7):
            status = "failed"
        elif i < milestone_done:
            status = "done"
        elif state == "running" and i == min(milestone_done, 7):
            status = "running"
        else:
            status = "pending"
        if rule_terms[i] and (i < milestone_done or state == "done"):
            check_status = check_state(rule_terms[i])
            if check_status in {"failed", "review"}:
                status = check_status
            # If no rule-level result was returned, retain the milestone status.
            # The expanded panel explicitly says evidence is unavailable; don't
            # label an entire stage as review-required merely because a check name
            # wasn't recorded by the existing validator.
        symbols = {"done": "✓", "running": "↻", "failed": "×", "review": "!", "pending": str(i+1)}
        state_labels = {"done": "Completed", "running": "In progress", "failed": "Failed", "review": "Review required / not verified", "pending": "Pending"}
        timing = ""
        keys = duration_keys[i]
        if isinstance(keys, tuple):
            vals = [timings.get(k) for k in keys if timings.get(k) is not None]
            if vals:
                total_ms = sum(vals)
                timing = f"{total_ms/1000:.1f} s" if total_ms >= 1000 else f"{total_ms:.0f} ms"
        else:
            timing = timing_label(keys)
        expanded = " open" if status in {"running", "failed"} else ""
        html += (
            f'<details class="ii-timeline-step {status}"{expanded}>'
            f'<summary class="ii-timeline-summary"><span class="ii-timeline-marker">{symbols[status]}</span>'
            f'<span class="ii-timeline-main"><span class="ii-timeline-title">{i+1}. {esc(title)}</span>'
            f'<span class="ii-timeline-hint">{esc(hint)}</span></span>'
            f'<span class="ii-timeline-time">{esc(timing)}</span><span class="ii-timeline-state-label {status}">{state_labels[status]}</span>'
            f'<span class="ii-timeline-chevron">›</span></summary>'
            f'<div class="ii-timeline-panel">{detail}</div></details>'
        )
    html += '</div>'
    return html


def render_decision_banner(decision, reason):
    values = {
        "APPROVED": ("approved", "✓", "INVOICE APPROVED"),
        "REJECTED": ("rejected", "✕", "INVOICE REJECTED"),
        "NEEDS REVIEW": ("review", "!", "MANUAL REVIEW REQUIRED"),
    }
    css, icon, label = values.get(decision, ("review", "!", "DECISION REQUIRES REVIEW"))
    st.markdown(
        f'<div class="ii-banner {css}"><div class="ii-banner-head"><span>{icon}</span><span>{label}</span></div>'
        f'<div class="ii-banner-reason">{html_lib.escape(str(reason or "No decision reason was recorded."))}</div></div>',
        unsafe_allow_html=True,
    )


def extraction_source_labels(methods, metadata):
    labels = []
    method_text = " ".join(str(item) for item in (methods or []))
    meta_method = str((metadata or {}).get("method", ""))
    if "Tesseract OCR" in method_text:
        labels.append(("OCR source", "#EAF6EF", "#205F40"))
    if "Native PDF text" in method_text:
        labels.append(("Native PDF text", "#EEF4FB", "#405C7D"))
    if not labels:
        labels.append(("Text source not identified", "#EEF4FB", "#405C7D"))
    if "conditional local AI fallback" in meta_method:
        labels.append(("AI fallback used", "#F1EDFC", "#5D4A8A"))
    else:
        labels.append(("Rule-based parser", "#EAF6EF", "#205F40"))
    chips = "".join(
        f'<span class="ii-chip" style="background:{bg};color:{fg};border-color:{bg}">{html_lib.escape(label)}</span>'
        for label, bg, fg in labels
    )
    st.markdown('<div class="ii-chip-row">' + chips + '</div>', unsafe_allow_html=True)


def render_decision_distribution(approved, review, rejected):
    rows = [("Approved", int(approved), "approved"), ("Needs review", int(review), "review"), ("Rejected", int(rejected), "rejected")]
    total = sum(value for _, value, _ in rows)
    pieces = []
    for label, value, kind in rows:
        pct = (value / total * 100) if total else 0
        pieces.append(
            f'<div class="ii-chart-row"><div class="ii-chart-meta"><span>{label}</span>'
            f'<span>{value} · {pct:.1f}%</span></div><div class="ii-chart-track">'
            f'<div class="ii-chart-fill {kind}" style="width:{pct:.1f}%"></div></div></div>'
        )
    st.markdown('<div class="ii-decision-chart">' + "".join(pieces) + '</div>', unsafe_allow_html=True)


try:
    po_modified_time = PO_FILE.stat().st_mtime if PO_FILE.exists() else None
    purchase_orders = load_purchase_orders(po_modified_time)
except Exception as error:
    st.error(f"Could not load the purchase-order dataset: {error}")
    st.stop()

# Shared read-only data for all workspace pages.
try:
    with sqlite3.connect(DB_PATH) as conn:
        history = pd.read_sql_query(
            """
            SELECT id, source_history_id, vendor_id, vendor_name, invoice_number,
                   invoice_date, po_number, subtotal, gst, invoice_total, currency,
                   decision, reason, created_at
            FROM invoice_history ORDER BY id DESC
            """,
            conn,
        )
        review_log = pd.read_sql_query(
            """
            SELECT r.id, r.history_id, h.vendor_id, h.vendor_name,
                   h.invoice_number, r.action, r.reviewer_reason, r.created_at
            FROM review_actions r
            LEFT JOIN invoice_history h ON h.id = r.history_id
            ORDER BY r.id DESC
            """,
            conn,
        )
except Exception as error:
    st.error(f"Could not load dashboard data: {error}")
    st.stop()

if history.empty:
    total_count = approved_total = rejected_total = review_total = 0
else:
    total_count = len(history)
    approved_total = int((history["decision"] == "APPROVED").sum())
    rejected_total = int((history["decision"] == "REJECTED").sum())
    review_total = int((history["decision"] == "NEEDS REVIEW").sum())


# 9. OVERVIEW
# ============================================================
if active_page == "Overview":
    # Operational summary: presentation only; all counts come from existing records.
    metrics = st.columns(4, gap="medium")
    metric_data = [
        ("Total submissions", total_count),
        ("Approved", approved_total),
        ("Needs review", review_total),
        ("Rejected", rejected_total),
    ]
    for column, (label, value) in zip(metrics, metric_data):
        with column:
            st.metric(label, value)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    attention_col, action_col = st.columns([1.8, 1], gap="large", vertical_alignment="top")

    with attention_col:
        pending = history[history["decision"] == "NEEDS REVIEW"].copy() if not history.empty else pd.DataFrame()
        with st.container(border=True):
            st.markdown(
                '<div class="ii-attention-title">Needs attention</div>'
                '<div class="ii-section-subtitle">Invoices waiting for a reviewer decision</div>',
                unsafe_allow_html=True,
            )
            if pending.empty:
                st.markdown(
                    '<div class="ii-empty">✓ No open review items. All submitted review cases have been resolved.</div>',
                    unsafe_allow_html=True,
                )
            else:
                for _, item in pending.head(3).iterrows():
                    vendor = html_lib.escape(str(item.get("vendor_name") or "Unknown vendor"))
                    invoice = html_lib.escape(str(item.get("invoice_number") or "No invoice number"))
                    reason_text = str(item.get("reason") or "Reviewer attention required")
                    reason = html_lib.escape(reason_text)
                    amount = html_lib.escape(format_inr(item.get("invoice_total"), item.get("currency") or "INR"))
                    st.markdown(
                        '<div class="ii-attention-item">'
                        f'<div class="ii-attention-meta"><b>{vendor}</b><span>{invoice}</span><span>{amount}</span></div>'
                        f'<div class="ii-attention-reason">{reason}</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                if len(pending) > 3:
                    st.caption(f"+ {len(pending) - 3} more invoices in the review queue.")
                if st.button("Open manual review queue", key="overview_open_review", use_container_width=True):
                    st.session_state["workspace_navigation"] = "Manual Review"
                    st.rerun()

    with action_col:
        st.markdown(
            '<div class="ii-card ii-process-card">'
            '<div class="ii-process-icon">＋</div>'
            '<div class="ii-process-title">Process a new invoice</div>'
            '<div class="ii-process-copy">Upload a supplier PDF, extract its details and validate it against your vendor and purchase-order records.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("＋  Process new invoice", type="primary", use_container_width=True, key="process_new_invoice"):
            st.session_state["workspace_navigation"] = "Process Invoice"
            st.rerun()
        st.markdown(
            '<div class="ii-mini-note">AI assists document extraction. Deterministic business rules make the financial decision.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    recent_col, snapshot_col = st.columns([1.65, 1], gap="large")
    with recent_col:
        st.markdown(
            '<div class="ii-section-title">Recent invoice activity</div>'
            '<div class="ii-section-subtitle">Latest submissions recorded in this workspace</div>',
            unsafe_allow_html=True,
        )
        if history.empty:
            st.markdown(
                '<div class="ii-empty">No invoices have been submitted yet. Select <b>Process new invoice</b> to begin.</div>',
                unsafe_allow_html=True,
            )
        else:
            recent = history.head(6).copy()
            recent_view = pd.DataFrame({
                "Vendor": recent["vendor_name"].fillna("Not identified"),
                "Invoice number": recent["invoice_number"].fillna("Not identified"),
                "PO number": recent["po_number"].fillna("Not found"),
                "Amount": recent.apply(lambda row: format_inr(row["invoice_total"], row.get("currency") or "INR"), axis=1),
                "Decision": recent["decision"],
                "Submitted": recent["created_at"],
            })
            show_light_table(recent_view, key="overview_recent_invoices")

    with snapshot_col:
        st.markdown(
            '<div class="ii-section-title">Procurement snapshot</div>'
            '<div class="ii-section-subtitle">Reference data available to validation</div>',
            unsafe_allow_html=True,
        )
        approved_vendor_count = int(purchase_orders["Vendor_Approved"].apply(is_approved).sum())
        open_po_count = int((purchase_orders["PO_Status"].astype(str).str.lower() == "open").sum())
        closed_po_count = int((purchase_orders["PO_Status"].astype(str).str.lower() == "closed").sum())
        snapshot_metrics = st.columns(2, gap="small")
        snapshot_metrics[0].metric("Approved vendors", approved_vendor_count)
        snapshot_metrics[1].metric("Open POs", open_po_count)
        snapshot_metrics[0].metric("Closed POs", closed_po_count)
        snapshot_metrics[1].metric("PO records", len(purchase_orders))


# 10. PROCESS INVOICE
# ============================================================
def clear_invoice_upload():
    """Clear the uploader and cached file before processing."""
    st.session_state["invoice_pdf_uploader"] = None
    for key in ("uploaded_pdf_bytes", "uploaded_pdf_name", "file_signature", "processed_file_signature"):
        st.session_state.pop(key, None)
    for key in ("last_validation", "last_invoice_data", "last_extracted_text", "last_extraction_methods", "last_extraction_metadata", "last_history_id", "last_vendor_resolution_note", "processing_error", "process_step_durations"):
        st.session_state.pop(key, None)
    st.session_state["process_stage"] = 0
    st.session_state["process_state"] = "pending"
    st.session_state.pop("process_failed_stage", None)


if active_page == "Process Invoice":
    # Prepared scenario loader: uses the same existing invoice pipeline.
    SCENARIO_OPTIONS = {
        "Happy path — approved invoice": {
            "filename": "sample_invoice_INV-1001.pdf",
            "expected": "Expected: invoice passes the normal vendor, duplicate and PO checks.",
        },
        "Duplicate invoice — exact duplicate": {
            "filename": "edge_duplicate_INV-1001.pdf",
            "expected": "Expected: duplicate detection identifies the previously submitted invoice.",
        },
        "Amount exceeds PO tolerance": {
            "filename": "edge_amount_exceeds_INV-1002.pdf",
            "expected": "Expected: PO amount/tolerance validation flags the invoice for review or rejection according to configured rules.",
        },
        "Missing PO number": {
            "filename": "edge_missing_PO_INV-1004.pdf",
            "expected": "Expected: missing PO information is surfaced and the invoice is routed for review.",
        },
        "Scanned invoice — OCR": {
            "filename": "sample-scanned-invoice.pdf",
            "expected": "Expected: scanned document text is extracted using OCR when native text is unavailable.",
        },
        "Unapproved vendor": {
            "filename": "edge_unapproved_vendor_INV-1003.pdf",
            "expected": "Expected: vendor approval validation prevents automatic approval.",
        },
    }

    with st.expander("Prepared Scenarios", expanded=False):
        st.markdown("Choose a tested scenario and load its PDF from your project folder. It will run through the same extraction, validation and history pipeline as a normal upload.")
        selected_scenario = st.selectbox(
            "Scenario", list(SCENARIO_OPTIONS.keys()), key="prepared_scenario_choice"
        )
        scenario_info = SCENARIO_OPTIONS[selected_scenario]
        scenario_filename = scenario_info["filename"]

        # Keep scenario PDFs in a predictable local folder. Also check the project
        # root for convenience if the user already copied the PDFs there.
        scenario_folder = PROJECT_DIR / "scenario_pdfs"
        scenario_path = scenario_folder / scenario_filename
        if not scenario_path.is_file():
            root_candidate = PROJECT_DIR / scenario_filename
            scenario_path = root_candidate if root_candidate.is_file() else scenario_path

        st.caption(f"Scenario PDF: {scenario_filename}")
        st.info(scenario_info["expected"])

        if scenario_path.is_file():
            st.caption(f"PDF found: {scenario_path.relative_to(PROJECT_DIR)}")
            with open(scenario_path, "rb") as scenario_file:
                scenario_bytes_for_preview = scenario_file.read()
            st.download_button(
                "View / download scenario PDF",
                data=scenario_bytes_for_preview,
                file_name=scenario_filename,
                mime="application/pdf",
                key="view_prepared_scenario_pdf",
                use_container_width=True,
            )
        else:
            st.warning(
                f"PDF not found. Copy your tested PDF into "
                f"`{scenario_folder}` (or the project root), then rerun the app."
            )

        if st.button(
            "Load scenario into invoice processor",
            key="load_prepared_scenario",
            use_container_width=True,
            disabled=(not scenario_path.is_file()),
        ):
            scenario_bytes = scenario_path.read_bytes()
            if not scenario_bytes.startswith(b"%PDF-"):
                st.error("The selected file does not have a valid PDF signature.")
            else:
                st.session_state["uploaded_pdf_bytes"] = scenario_bytes
                st.session_state["uploaded_pdf_name"] = scenario_filename
                st.session_state["file_signature"] = hashlib.sha256(scenario_bytes).hexdigest()
                st.session_state.pop("processed_file_signature", None)
                st.session_state["process_stage"] = 0
                st.session_state["process_state"] = "pending"
                st.session_state.pop("process_failed_stage", None)
                for reset_key in (
                    "last_validation", "last_invoice_data", "last_extracted_text",
                    "last_extraction_methods", "last_extraction_metadata",
                    "last_history_id", "last_vendor_resolution_note",
                    "processing_error", "process_step_durations",
                ):
                    st.session_state.pop(reset_key, None)
                st.success(f"Loaded {scenario_filename}. Continue below and click Process invoice now.")
                st.rerun()

    st.markdown('<div class="ii-section-title" style="margin-top:0">Add invoice</div><div class="ii-section-subtitle">Choose a supplier invoice PDF. Digital and scanned documents are supported.</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose an invoice PDF", type=["pdf"], help="Upload a text-based or scanned PDF invoice.", key="invoice_pdf_uploader",
    )
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name
        st.session_state["uploaded_pdf_bytes"] = file_bytes
        st.session_state["uploaded_pdf_name"] = file_name
    else:
        file_bytes = st.session_state.get("uploaded_pdf_bytes")
        file_name = st.session_state.get("uploaded_pdf_name")

    valid_pdf_selected = bool(file_bytes and file_bytes.startswith(b"%PDF-"))
    if file_bytes:
        st.markdown(
            f'<div class="ii-card"><b style="color:#294765">Selected document</b><div style="margin-top:5px;color:#52677F">📄 {html_lib.escape(str(file_name or "Invoice PDF"))} · {len(file_bytes) / 1024:.1f} KB · {"PDF header verified" if valid_pdf_selected else "PDF signature not verified"}</div></div>',
            unsafe_allow_html=True,
        )
        clear_col, _ = st.columns([1, 4])
        with clear_col:
            st.button("Remove selected file", key="remove_invoice_file", on_click=clear_invoice_upload, use_container_width=True)
    else:
        st.caption("No invoice selected yet.")

    # The action is immediately below the upload control and is unavailable until
    # a PDF with a valid signature is selected.
    current_file_signature = hashlib.sha256(file_bytes).hexdigest() if file_bytes else None
    already_processed = bool(current_file_signature and st.session_state.get("processed_file_signature") == current_file_signature)
    process_clicked = st.button(
        "Invoice processed" if already_processed else "Process invoice now",
        type="primary", use_container_width=True,
        key="run_invoice_processing", disabled=(not valid_pdf_selected or already_processed),
    )
    if already_processed:
        st.caption("This exact file has already been processed. Upload a different file to start a new run.")

    with st.expander("Processing options", expanded=False):
        st.markdown("Use forced OCR only for poor scans. AI runs conditionally when the fast parser needs help.")
        force_ocr = st.checkbox(
            "Force OCR on every page", value=False,
            help="Leave off for normal digital PDFs. Turn on for poor-quality scans or pages whose text is not being read correctly.",
            key="force_ocr_option",
        )
        use_local_ai = st.checkbox(
            "Enable conditional AI fallback", value=True,
            help="The fast parser runs first. Local Ollama is called only when core fields or standard line items are missing.",
            key="conditional_ai_option",
        )
        with st.expander("About extraction options"):
            st.markdown("AI assists with reading unfamiliar invoice layouts. It does not make the financial approval decision. Deterministic checks remain responsible for vendor, duplicate, tax and PO validation.")

    workflow_placeholder = st.empty()

    # --- Existing upload and processing pipeline: deliberately preserved. ---
    if file_bytes:
        file_signature = hashlib.sha256(file_bytes).hexdigest()
        if st.session_state.get("file_signature") != file_signature:
            st.session_state["file_signature"] = file_signature
            st.session_state["process_stage"] = 0
            st.session_state["process_state"] = "pending"
            st.session_state.pop("process_failed_stage", None)
            st.session_state.pop("process_step_durations", None)
            for key in [
                "last_validation", "last_invoice_data", "last_extracted_text", "last_extraction_methods",
                "last_extraction_metadata", "processing_error", "last_history_id",
            ]:
                st.session_state.pop(key, None)
            st.session_state["process_state"] = "pending"
            st.session_state.pop("processed_file_signature", None)

        current_state = st.session_state.get("process_state", "pending")
        if current_state in {"running", "done", "failed"} and not process_clicked:
            workflow_placeholder.markdown(
                render_process_workflow(
                    int(st.session_state.get("process_stage", 0)),
                    (st.session_state.get("last_validation") or {}).get("decision"),
                    current_state, st.session_state.get("process_failed_stage"),
                ),
                unsafe_allow_html=True,
            )

        if process_clicked:
            try:
                st.session_state.pop("processing_error", None)
                st.session_state["process_stage"] = 0
                st.session_state["process_state"] = "running"
                st.session_state.pop("process_failed_stage", None)
                st.session_state["process_step_durations"] = {}
                process_started_at = time.perf_counter()
                workflow_placeholder.markdown(render_process_workflow(0, state="running"), unsafe_allow_html=True)
                with st.status("Invoice processing started...", expanded=True) as status:
                    status.write("1. Checking uploaded PDF...")
                    if not file_bytes:
                        raise ValueError("The uploaded PDF is empty.")
                    if not file_bytes.startswith(b"%PDF-"):
                        raise ValueError("The uploaded file is not a valid PDF.")
                    st.session_state["process_step_durations"]["receive"] = (time.perf_counter() - process_started_at) * 1000
                    status.write("PDF upload validated.")

                    status.write("2. Extracting invoice text...")
                    read_started_at = time.perf_counter()
                    extracted_text, extraction_methods = extract_pdf_text(file_bytes, force_ocr=force_ocr)
                    st.session_state["process_step_durations"]["read"] = (time.perf_counter() - read_started_at) * 1000
                    if not extracted_text.strip():
                        raise ValueError("No readable text was found in the invoice.")
                    status.write("PDF text extraction completed.")
                    st.session_state["last_extracted_text"] = extracted_text
                    st.session_state["last_extraction_methods"] = extraction_methods
                    st.session_state["process_stage"] = 1
                    workflow_placeholder.markdown(render_process_workflow(1, state="running"), unsafe_allow_html=True)

                    status.write("3. Extracting fields with the fast parser; using AI only when needed...")
                    fields_started_at = time.perf_counter()
                    invoice_data, extraction_metadata = extract_invoice_fields_with_ai(extracted_text, use_ai=use_local_ai)
                    st.session_state["process_step_durations"]["fields"] = (time.perf_counter() - fields_started_at) * 1000
                    status.write(f"Extraction method: {extraction_metadata['method']}")
                    status.write("Invoice field extraction completed.")
                    st.session_state["last_invoice_data"] = invoice_data
                    st.session_state["last_extraction_metadata"] = extraction_metadata
                    st.session_state["process_stage"] = 2
                    workflow_placeholder.markdown(render_process_workflow(2, state="running"), unsafe_allow_html=True)

                    status.write("4. Matching vendor and purchase order...")
                    vendor_started_at = time.perf_counter()
                    vendor_resolution_note = resolve_vendor_id_from_master(invoice_data, purchase_orders)
                    st.session_state["process_step_durations"]["vendor"] = (time.perf_counter() - vendor_started_at) * 1000
                    st.session_state["last_vendor_resolution_note"] = vendor_resolution_note
                    st.session_state["process_stage"] = 3
                    workflow_placeholder.markdown(render_process_workflow(3, state="running"), unsafe_allow_html=True)

                    status.write("5. Checking duplicate, vendor and PO rules...")
                    validation_started_at = time.perf_counter()
                    result = validate_invoice(invoice_data, purchase_orders)
                    validation_elapsed_ms = (time.perf_counter() - validation_started_at) * 1000
                    st.session_state["process_step_durations"]["validation"] = validation_elapsed_ms
                    extraction_warnings = extraction_metadata.get("warnings", [])
                    if extraction_warnings:
                        if result["decision"] != "REJECTED":
                            result["decision"] = "NEEDS REVIEW"
                        result["reason"] += "\n\nExtraction verification required: " + " ".join(extraction_warnings)
                        result["checks"].append({
                            "Validation Check": "AI Extraction Consistency",
                            "Status": "REVIEW",
                            "Details": " ".join(extraction_warnings),
                        })
                    else:
                        result["checks"].append({
                            "Validation Check": "AI Extraction Consistency",
                            "Status": "PASS" if use_local_ai else "NOT USED",
                            "Details": (
                                "No AI/rule-based conflicts or model uncertainty notes were returned."
                                if use_local_ai else "Local AI extraction was disabled; rule-based extraction was used."
                            ),
                        })
                    if vendor_resolution_note:
                        result["reason"] = result["reason"] + "\n\nVendor identity: " + vendor_resolution_note
                    status.write("Validation completed.")
                    st.session_state["last_validation"] = result
                    st.session_state["process_stage"] = 4
                    workflow_placeholder.markdown(render_process_workflow(4, state="running"), unsafe_allow_html=True)

                    status.write("6. Saving decision to processing history...")
                    save_started_at = time.perf_counter()
                    history_id = save_invoice(invoice_data, result["decision"], result["reason"])
                    st.session_state["process_step_durations"]["save"] = (time.perf_counter() - save_started_at) * 1000
                    st.session_state["last_history_id"] = history_id
                    st.session_state["last_validation"] = result
                    st.session_state["last_invoice_data"] = invoice_data
                    st.session_state["last_vendor_resolution_note"] = vendor_resolution_note
                    st.session_state["last_extraction_metadata"] = extraction_metadata
                    st.session_state["last_extracted_text"] = extracted_text
                    st.session_state["last_extraction_methods"] = extraction_methods
                    st.session_state["process_stage"] = 5
                    st.session_state["process_state"] = "done"
                    st.session_state["processed_file_signature"] = file_signature
                    workflow_placeholder.markdown(render_process_workflow(5, result["decision"], "done"), unsafe_allow_html=True)
                    status.update(label="Invoice processing completed!", state="complete", expanded=True)
            except Exception as error:
                st.session_state["processing_error"] = str(error)
                st.session_state["process_state"] = "failed"
                st.session_state["process_failed_stage"] = int(st.session_state.get("process_stage", 0))
                workflow_placeholder.markdown(
                    render_process_workflow(
                        int(st.session_state.get("process_stage", 0)),
                        state="failed", failed_stage=st.session_state.get("process_failed_stage"),
                    ),
                    unsafe_allow_html=True,
                )

        processing_error = st.session_state.get("processing_error")
        if processing_error:
            st.error(f"Invoice processing error: {processing_error}")
            st.info("For scanned invoices, verify that Tesseract and its English language data are installed correctly.")

        invoice_data = st.session_state.get("last_invoice_data")
        if invoice_data is not None:
            result = st.session_state.get("last_validation")
            if result is not None:
                # Result first: outcome is the most important information for an AP reviewer.
                render_decision_banner(result["decision"], result.get("reason"))
                extraction_metadata = st.session_state.get("last_extraction_metadata", {})
                extraction_methods = st.session_state.get("last_extraction_methods", [])
                extraction_source_labels(extraction_methods, extraction_metadata)

                st.markdown('<div class="ii-section-title" style="margin-top:18px">Processing results</div>', unsafe_allow_html=True)
                st.caption("Field-level extraction, arithmetic checks, duplicate results and PO matching evidence are available in the corresponding expandable workflow stages above.")
                with st.expander("Extraction warnings and technical notes", expanded=bool(extraction_metadata.get("warnings") or extraction_metadata.get("informational"))):
                    st.write("**PDF extraction methods**")
                    for method in extraction_methods:
                        st.write(method)
                    st.write("**Field extraction method**")
                    st.write(extraction_metadata.get("method", "Unknown"))
                    for note in extraction_metadata.get("informational", []):
                        st.info(note)
                    for warning in extraction_metadata.get("warnings", []):
                        st.warning(warning)
                    with st.expander("View raw extracted text"):
                        st.text_area(
                            "Extracted PDF text", value=st.session_state.get("last_extracted_text", ""),
                            height=220, key="raw_invoice_text_view",
                        )

                decision = result["decision"]
                history_id = st.session_state.get("last_history_id")
                amount_fields = {"Subtotal", "GST", "Total Amount"}
                # HUMAN-IN-THE-LOOP: existing correction and reviewer controls continue below.
                if decision == "NEEDS REVIEW" and history_id is not None:
                    st.divider()
                    st.markdown('<div class="ii-section-title">Correct extracted details</div>', unsafe_allow_html=True)
                    st.info("Review the extracted values against the original invoice. Correct missing or inaccurate fields, then rerun validation. Do not guess values that are not supported by the invoice.")

                    po_suggestion_candidates = []
                    if not str(invoice_data.get("PO Number") or "").strip():
                        st.markdown("#### Suggested purchase orders")
                        st.caption("Suggestions are based on vendor ID, open PO status, vendor approval and remaining tolerance balance. They are not proof of the correct PO.")
                        po_suggestion_candidates, suggestion_note = suggest_purchase_orders(invoice_data, purchase_orders)
                        if po_suggestion_candidates:
                            suggestion_rows = []
                            for candidate in po_suggestion_candidates:
                                suggestion_rows.append({
                                    "PO number": candidate["PO_ID"], "Vendor": candidate["Vendor_Name"],
                                    "Vendor approved": "Yes" if candidate["Vendor_Approved"] else "No",
                                    "PO amount": format_inr(candidate["PO_Amount"], candidate.get("Currency") or "INR"),
                                    "Tolerance": f"{candidate['Tolerance_Percent']:.2f}%" if candidate["Tolerance_Percent"] is not None else "Unknown",
                                    "Previously approved": format_inr(candidate["Previously_Approved"], candidate.get("Currency") or "INR"),
                                    "Remaining allowable": format_inr(candidate["Remaining_Allowable"], candidate.get("Currency") or "INR"),
                                    "Assessment": candidate["Assessment"],
                                })
                            show_light_table(pd.DataFrame(suggestion_rows), key="process_po_suggestions")
                            if any(item["Suitable_By_Automated_Checks"] for item in po_suggestion_candidates):
                                st.info(suggestion_note)
                            else:
                                st.warning(suggestion_note)
                        else:
                            st.warning(suggestion_note)

                    def editable_default(field_name):
                        current = invoice_data.get(field_name)
                        return "" if current is None or (isinstance(current, float) and pd.isna(current)) else str(current)

                    with st.form(key=f"correct_invoice_form_{history_id}"):
                        st.markdown("**Correct the fields supported by your source document**")
                        corrected_vendor_name = st.text_input("Vendor Name", value=editable_default("Vendor Name"))
                        corrected_vendor_id = st.text_input("Vendor ID", value=editable_default("Vendor ID"))
                        corrected_invoice_number = st.text_input("Invoice Number", value=editable_default("Invoice Number"))
                        corrected_invoice_date = st.text_input("Invoice Date", value=editable_default("Invoice Date"))
                        selected_suggested_po = "No suggested PO selected"
                        if po_suggestion_candidates:
                            po_options = ["No suggested PO selected"] + [item["PO_ID"] for item in po_suggestion_candidates]
                            selected_suggested_po = st.selectbox(
                                "Choose a suggested PO (optional)", options=po_options,
                                help="The system will not assign this PO automatically. Verify it against supporting records first.",
                            )
                        corrected_po_number_manual = st.text_input(
                            "PO Number (or enter manually)", value=editable_default("PO Number"),
                            help="Use a PO number only when supported by the invoice or confirmed through procurement records.",
                        )
                        confirm_po_evidence = st.checkbox("I verified this PO number against the invoice or supporting procurement records.", value=False)
                        corrected_subtotal = st.text_input("Subtotal", value=editable_default("Subtotal"))
                        corrected_gst = st.text_input("GST / Tax", value=editable_default("GST"))
                        corrected_total = st.text_input("Total Amount", value=editable_default("Total Amount"))
                        correction_submitted = st.form_submit_button("Save corrections & re-run validation", type="primary", width="stretch")

                    if correction_submitted:
                        chosen_po_number = selected_suggested_po if selected_suggested_po != "No suggested PO selected" else corrected_po_number_manual
                        corrected_invoice = dict(invoice_data)
                        corrected_invoice.update({
                            "Vendor Name": corrected_vendor_name.strip() or None,
                            "Vendor ID": corrected_vendor_id.strip() or None,
                            "Invoice Number": corrected_invoice_number.strip() or None,
                            "Invoice Date": corrected_invoice_date.strip() or None,
                            "PO Number": chosen_po_number.strip() or None,
                            "Subtotal": corrected_subtotal.strip() or None,
                            "GST": corrected_gst.strip() or None,
                            "Total Amount": corrected_total.strip() or None,
                        })
                        corrected_fields = []
                        for field_name, new_value in corrected_invoice.items():
                            old_value = invoice_data.get(field_name)
                            if field_name in amount_fields:
                                same_value = to_number(old_value) == to_number(new_value)
                            elif field_name == "Invoice Date":
                                same_value = normalize_invoice_date(old_value) == normalize_invoice_date(new_value)
                            else:
                                same_value = normalize_text(old_value) == normalize_text(new_value)
                            if not same_value:
                                corrected_fields.append(field_name)
                        po_was_changed = normalize_text(corrected_invoice.get("PO Number")) != normalize_text(invoice_data.get("PO Number"))
                        if po_was_changed and corrected_invoice.get("PO Number") and not confirm_po_evidence:
                            st.error("Before using a newly entered or suggested PO, confirm that you verified it against the invoice or supporting procurement records.")
                        elif not corrected_fields:
                            st.warning("No changes detected. Edit at least one field before rerunning validation.")
                        else:
                            try:
                                with st.status("Revalidating corrected invoice...", expanded=True) as correction_status:
                                    correction_status.write("Applying reviewer corrections...")
                                    correction_status.write("Rerunning duplicate, vendor, tax and PO checks...")
                                    corrected_result = validate_invoice(
                                        corrected_invoice, purchase_orders, exclude_history_id=history_id,
                                        manual_correction=True, corrected_fields=corrected_fields,
                                        po_human_confirmed=po_was_changed and confirm_po_evidence,
                                    )
                                    correction_status.write("Saving the new review outcome...")
                                    corrected_history_id = save_invoice(
                                        corrected_invoice, corrected_result["decision"], corrected_result["reason"],
                                        source_history_id=history_id,
                                    )
                                    correction_status.update(label="Manual correction and revalidation completed.", state="complete", expanded=True)
                                st.session_state["last_invoice_data"] = corrected_invoice
                                st.session_state["last_validation"] = corrected_result
                                st.session_state["last_history_id"] = corrected_history_id
                                st.success("Corrections saved as a new history entry. The original submission remains in the audit history.")
                                st.rerun()
                            except Exception as correction_error:
                                st.error(f"Could not revalidate the corrected invoice: {correction_error}")

                    st.markdown('<div class="ii-section-title">Reviewer actions</div>', unsafe_allow_html=True)
                    st.caption("Human actions are recorded separately from the automated validation result.")
                    with st.form(key=f"reject_invoice_form_{history_id}"):
                        reject_reason = st.text_area("Reason for rejecting this invoice (required)", placeholder="Example: Procurement confirmed that the goods were never ordered.")
                        reject_clicked = st.form_submit_button("Record human rejection", type="secondary", width="stretch")
                    if reject_clicked:
                        if not reject_reason.strip():
                            st.error("Enter a reason before recording a rejection.")
                        else:
                            save_review_action(history_id, "HUMAN_REJECTED", reject_reason)
                            st.success("Human rejection recorded in the review audit log.")
                            st.rerun()

                    with st.form(key=f"escalate_invoice_form_{history_id}"):
                        escalation_reason = st.text_area("Reason for keeping pending / escalating (required)", placeholder="Example: PO reference is missing; procurement confirmation is awaited.")
                        escalate_clicked = st.form_submit_button("Keep pending / escalate", width="stretch")
                    if escalate_clicked:
                        if not escalation_reason.strip():
                            st.error("Enter a note before keeping the invoice pending.")
                        else:
                            save_review_action(history_id, "ESCALATED", escalation_reason)
                            st.success("Invoice escalation recorded in the review audit log.")
                            st.rerun()
    else:
        st.markdown('<div class="ii-empty">Upload a supplier invoice PDF, then select <b>Process invoice now</b>. The expandable processing trace will appear here after processing starts.</div>', unsafe_allow_html=True)


# 11. INVOICE HISTORY
# ============================================================
if active_page == "Invoice History":
    if history.empty:
        st.markdown('<div class="ii-empty">No invoice submissions yet. Process an invoice to create the first history record.</div>', unsafe_allow_html=True)
    else:
        filter_left, filter_right = st.columns([2, 1])
        with filter_left:
            history_query = st.text_input("Search invoices", placeholder="Search vendor, invoice number or PO...", key="history_search")
        with filter_right:
            decision_filter = st.selectbox("Decision", ["All", "APPROVED", "NEEDS REVIEW", "REJECTED"], key="history_decision_filter")

        filtered_history = history.copy()
        if history_query.strip():
            mask = (
                filtered_history["vendor_name"].fillna("").str.contains(history_query, case=False, na=False)
                | filtered_history["invoice_number"].fillna("").str.contains(history_query, case=False, na=False)
                | filtered_history["po_number"].fillna("").str.contains(history_query, case=False, na=False)
            )
            filtered_history = filtered_history[mask]
        if decision_filter != "All":
            filtered_history = filtered_history[filtered_history["decision"] == decision_filter]
        st.caption(f"Showing {len(filtered_history)} of {len(history)} submissions.")
        history_view = pd.DataFrame({
            "Record ID": filtered_history["id"],
            "Vendor": filtered_history["vendor_name"].fillna("Not identified"),
            "Invoice number": filtered_history["invoice_number"].fillna("Not identified"),
            "Invoice date": filtered_history["invoice_date"].fillna("Not found"),
            "PO number": filtered_history["po_number"].fillna("Not found"),
            "Amount": filtered_history.apply(lambda row: format_inr(row["invoice_total"], row.get("currency") or "INR"), axis=1),
            "Decision": filtered_history["decision"],
            "Submitted": filtered_history["created_at"],
            "Reason preview": filtered_history["reason"].fillna("").apply(lambda value: value[:145] + ("…" if len(value) > 145 else "")),
        })
        show_light_table(history_view, key="invoice_history_table")
        if not filtered_history.empty:
            history_options = filtered_history["id"].astype(int).tolist()
            selected_history_id = st.selectbox(
                "Open a record to read the full decision reason",
                history_options,
                format_func=lambda value: f"#{value} · " + str(filtered_history.loc[filtered_history["id"] == value, "invoice_number"].iloc[0]),
                key="history_detail_id",
            )
            selected_row = filtered_history[filtered_history["id"] == selected_history_id].iloc[0]
            with st.expander("Full decision details", expanded=True):
                st.markdown(f"**Vendor:** {html_lib.escape(str(selected_row['vendor_name'] or 'Not identified'))}")
                render_decision_banner(str(selected_row["decision"]), str(selected_row["reason"] or ""))
        history_csv = filtered_history.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered invoice history (CSV)", history_csv, file_name="invoice_processing_history.csv", mime="text/csv")


# 12. MANUAL REVIEW
# ============================================================
if active_page == "Manual Review":
    pending_history = history[history["decision"] == "NEEDS REVIEW"].copy() if not history.empty else pd.DataFrame()
    metric_cols = st.columns(2)
    metric_cols[0].metric("Invoices awaiting review", len(pending_history))
    metric_cols[1].metric("Recorded reviewer actions", len(review_log))
    st.markdown('<div class="ii-section-title">Open review items</div>', unsafe_allow_html=True)

    if pending_history.empty:
        st.markdown('<div class="ii-empty">✓ There are no invoices currently marked Needs review.</div>', unsafe_allow_html=True)
    else:
        pending_view = pd.DataFrame({
            "Record ID": pending_history["id"],
            "Vendor": pending_history["vendor_name"].fillna("Not identified"),
            "Invoice number": pending_history["invoice_number"].fillna("Not identified"),
            "PO number": pending_history["po_number"].fillna("Not found"),
            "Amount": pending_history.apply(lambda row: format_inr(row["invoice_total"], row.get("currency") or "INR"), axis=1),
            "Decision": pending_history["decision"],
            "Review reason": pending_history["reason"].fillna("").apply(lambda value: value[:160] + ("…" if len(value) > 160 else "")),
            "Submitted": pending_history["created_at"],
        })
        show_light_table(pending_view, key="manual_review_queue")
        options = pending_history.to_dict("records")
        option_labels = {
            int(row["id"]): f"#{int(row['id'])} · {row.get('vendor_name') or 'Unknown vendor'} · {row.get('invoice_number') or 'No invoice number'}"
            for row in options
        }
        selected_id = st.selectbox(
            "Select an invoice to review", options=[int(row["id"]) for row in options],
            format_func=lambda value: option_labels.get(value, str(value)), key="manual_review_selected_id",
        )
        selected_record = pending_history[pending_history["id"] == selected_id].iloc[0]
        selected_invoice_html = html_lib.escape(str(selected_record['invoice_number'] or 'Not identified'))
        selected_vendor_html = html_lib.escape(str(selected_record['vendor_name'] or 'Unknown vendor'))
        selected_reason_html = html_lib.escape(str(selected_record['reason'] or 'No reason was recorded.'))
        st.markdown(
            f'<div class="ii-card"><b style="color:#294765">Selected invoice:</b> {selected_invoice_html} · {selected_vendor_html}'
            f'<div style="margin-top:8px;color:#344B66"><b>Original automated reason:</b><br>{selected_reason_html}</div></div>',
            unsafe_allow_html=True,
        )

        with st.form("manual_review_action_form"):
            action_type = st.radio(
                "Reviewer action",
                ["Keep pending / escalate", "Record human rejection", "Confirm not a duplicate and approve"],
                horizontal=False,
                help="Human approval is an explicit override for a NEEDS REVIEW record only. REJECTED records cannot be approved here.",
            )
            approve_not_duplicate = st.checkbox("I checked the vendor, invoice number, amount and date against existing records and confirmed this is not a duplicate.")
            approve_evidence = st.checkbox("I verified the outstanding vendor / PO / tax / document evidence and resolved the review issue.")
            reviewer_reason = st.text_area("Reviewer note (required)", placeholder="Record what you checked, the evidence consulted and why this action is appropriate.")
            submit_review_action = st.form_submit_button("Save reviewer decision", type="primary", width="stretch")
        if submit_review_action:
            if not reviewer_reason.strip():
                st.error("Enter a reviewer note before saving the action.")
            elif action_type == "Confirm not a duplicate and approve":
                if not approve_not_duplicate or not approve_evidence:
                    st.error("To approve, confirm both the duplicate check and the supporting business evidence.")
                else:
                    try:
                        record_human_review_approval(selected_id, reviewer_reason)
                        st.success("Human approval recorded. The original automated reason remains in the record, and the reviewer action is in the audit trail.")
                        st.rerun()
                    except Exception as approval_error:
                        st.error(f"Could not record human approval: {approval_error}")
            else:
                action_code = "ESCALATED" if action_type == "Keep pending / escalate" else "HUMAN_REJECTED"
                save_review_action(selected_id, action_code, reviewer_reason)
                st.success("Reviewer action recorded in the audit trail.")
                st.rerun()

    st.markdown('<div class="ii-section-title">Human review audit trail</div>', unsafe_allow_html=True)
    if review_log.empty:
        st.markdown('<div class="ii-empty">No human review actions have been recorded yet.</div>', unsafe_allow_html=True)
    else:
        audit_view = pd.DataFrame({
            "Audit ID": review_log["id"], "History ID": review_log["history_id"],
            "Vendor": review_log["vendor_name"].fillna("Not identified"),
            "Invoice number": review_log["invoice_number"].fillna("Not identified"),
            "Reviewer action": review_log["action"].replace({"HUMAN_APPROVED_AFTER_REVIEW": "Human approved", "HUMAN_REJECTED": "Human rejected", "ESCALATED": "Escalated"}),
            "Reviewer reason": review_log["reviewer_reason"], "Submitted": review_log["created_at"],
        })
        show_light_table(audit_view, key="manual_review_audit_log")
        audit_csv = review_log.to_csv(index=False).encode("utf-8")
        st.download_button("Download human review audit log (CSV)", audit_csv, file_name="human_review_audit_log.csv", mime="text/csv")


# 13. PURCHASE ORDERS
# ============================================================
if active_page == "Purchase Orders":
    approved_vendor_count = int(purchase_orders["Vendor_Approved"].apply(is_approved).sum())
    open_po_count = int((purchase_orders["PO_Status"].astype(str).str.lower() == "open").sum())
    closed_po_count = int((purchase_orders["PO_Status"].astype(str).str.lower() == "closed").sum())
    po_metrics = st.columns(4)
    po_metrics[0].metric("Total purchase orders", len(purchase_orders))
    po_metrics[1].metric("Approved vendor records", approved_vendor_count)
    po_metrics[2].metric("Open POs", open_po_count)
    po_metrics[3].metric("Closed POs", closed_po_count)
    po_search = st.text_input("Search purchase orders", placeholder="Search PO number, vendor or vendor ID...", key="purchase_order_search")
    po_view = purchase_orders.copy()
    if po_search.strip():
        po_mask = (
            po_view["PO_ID"].astype(str).str.contains(po_search, case=False, na=False)
            | po_view["Vendor_Name"].astype(str).str.contains(po_search, case=False, na=False)
            | po_view["Vendor_ID"].astype(str).str.contains(po_search, case=False, na=False)
        )
        po_view = po_view[po_mask]
    po_display = pd.DataFrame({
        "PO number": po_view["PO_ID"], "Vendor": po_view["Vendor_Name"],
        "Vendor ID": po_view["Vendor_ID"],
        "Vendor approved": po_view["Vendor_Approved"].apply(lambda value: "Yes" if is_approved(value) else "No"),
        "PO amount": po_view.apply(lambda row: format_inr(row["PO_Amount"], row.get("Currency") or "INR"), axis=1),
        "Currency": po_view["Currency"],
        "Tolerance": po_view["Tolerance_Percent"].apply(lambda value: f"{float(value):g}%" if not _is_missing_display(value) else "Unknown"),
        "Status": po_view["PO_Status"],
    })
    show_light_table(po_display, key="purchase_orders_table")
    po_csv = po_view.to_csv(index=False).encode("utf-8")
    st.download_button("Download purchase-order data (CSV)", po_csv, file_name="purchase_orders.csv", mime="text/csv")


# 14. REPORTS
# ============================================================
if active_page == "Reports":
    report_metrics = st.columns(4)
    report_metrics[0].metric("Total submissions", total_count)
    report_metrics[1].metric("Approval rate", f"{(approved_total / total_count * 100):.1f}%" if total_count else "—")
    report_metrics[2].metric("Review rate", f"{(review_total / total_count * 100):.1f}%" if total_count else "—")
    report_metrics[3].metric("Rejection rate", f"{(rejected_total / total_count * 100):.1f}%" if total_count else "—")
    st.markdown('<div class="ii-section-title">Decision distribution</div><div class="ii-section-subtitle">Recorded invoice outcomes in the current history</div>', unsafe_allow_html=True)
    render_decision_distribution(approved_total, review_total, rejected_total)
    st.markdown('<div class="ii-section-title">Data exports</div>', unsafe_allow_html=True)
    export_left, export_right = st.columns(2)
    with export_left:
        all_history_csv = history.to_csv(index=False).encode("utf-8")
        st.download_button("Download invoice history (CSV)", all_history_csv, file_name="invoice_processing_history.csv", mime="text/csv", use_container_width=True)
    with export_right:
        all_audit_csv = review_log.to_csv(index=False).encode("utf-8")
        st.download_button("Download review audit log (CSV)", all_audit_csv, file_name="human_review_audit_log.csv", mime="text/csv", use_container_width=True)


# 15. FOOTER
# ============================================================

st.divider()
st.markdown(
    "<div class='ii-muted-inline'>Fictional demonstration data · Finance operations workflow</div>",
    unsafe_allow_html=True,
)
