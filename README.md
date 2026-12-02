# Invoice Intelligence

An AI-assisted invoice processing application that extracts invoice information, validates business rules, detects duplicate invoices, matches purchase orders, and maintains invoice history with manual review support.

## 🔗 Live Application

**Deployed App:** https://zamp-invoice-processing-fqtv.onrender.com

## Apply the Update

Replace `app.py` and `.streamlit/config.toml` in the existing project.

Keep the existing `invoice_history.db`, `.env`, `.venv`, `ai_extractor.py`, `requirements.txt`, `packages.txt`, and `po_dataset.csv`.

The ZIP includes matching copies of support files for reference; do not overwrite user-specific secrets or history.

## To run the application locally, start the Streamlit server:

```powershell
streamlit run app.py
```
Open http://localhost:8501 in your browser.

## What Each Page Does

- **Overview:** Summarizes invoice counts, shows items awaiting attention, recent activity, and a shortcut to process a new invoice.
- **Process Invoice:** Receives a PDF, extracts fields, runs vendor, duplicate, PO, tax, and amount checks, and displays a five-step workflow. Results show the decision banner first, extracted fields beside validation checks, then the PO comparison. Technical and raw details are available in expanders.
- **Invoice History:** Search and filter past submissions, open full reasons, and export invoice history.
- **Manual Review:** Reviewers can keep an item pending, reject it, or approve a `NEEDS REVIEW` invoice after checking duplicate status and supporting evidence and entering a note. Human approval is explicitly logged separately.
- **Purchase Orders:** Browse the PO master with friendly labels, Yes/No vendor approval, and formatted money and tolerance values.
- **Reports:** Show decision distribution and exportable summaries.

The sidebar includes the sole navigation, workspace status, system checks, About/help, and confirmation-protected demo history reset. Reset deletes invoice history and review audit records; back up first and use only when a clean demo dataset is intended.

## Processing Explanation

1. The document is received and native text is extracted where available; scanned or image-only pages use OCR.
2. The fast rule-based parser reads known invoice patterns. Conditional local AI fallback may run when required information cannot be identified, if Ollama is available.
3. The application validates required fields, duplicate status, vendor identity, PO status, tax arithmetic, and PO amount tolerance.
4. The system displays the most appropriate automated decision with its reasons and supporting checks.
5. A reviewer can correct or disposition a `NEEDS REVIEW` invoice. A manual approval requires duplicate verification, evidence verification, and a written note, and is separately logged.

**Principle:** AI helps read the document; deterministic business rules make the automated decision. A human approval is a separately recorded reviewer action.

## AI and Deployment

Local AI fallback requires Ollama running on the same machine. Streamlit Community Cloud does not automatically have access to local Ollama. Cloud deployment needs a hosted model endpoint/API, or the deployed version must visibly run in rules-only mode.

## Testing and Sample Data

See `UI_TEST_REPORT.md` for what was tested and the limitations.

`sample_tests/` contains the supplied Gulf Foods digital invoice and an image-only OCR fixture derived from that invoice.
