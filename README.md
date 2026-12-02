# Zamp.AI – Intelligent Invoice Processing System

Intelligent Invoice Processing System is an AI-assisted invoice processing application designed to automate invoice data extraction, validation, duplicate detection, purchase order matching, and exception handling.

It combines AI-powered document extraction with deterministic business rules to improve invoice processing accuracy and maintain traceable review decisions.

##  Application Links

- **Deployed Application:** https://zamp-invoice-processing-fqtv.onrender.com
- **Local Application:** http://localhost:8501
- To run the application locally, start the Streamlit server:
streamlit run app.py
Then open http://localhost:8501 in your browser.

##  Key Features

- **AI-Powered Invoice Extraction:** Extracts relevant invoice information from uploaded PDF documents.
- **OCR Support:** Processes scanned and image-based invoices.
- **Vendor Validation:** Checks vendor identity and approval status.
- **Duplicate Detection:** Identifies previously submitted invoices and potential duplicates.
- **Purchase Order Matching:** Validates invoice details against purchase order records.
- **Tax and Amount Validation:** Checks tax calculations and purchase order amount tolerance.
- **Manual Review:** Allows reviewers to inspect, approve, reject, or keep flagged invoices pending.
- **Invoice History:** Maintains processing records and decision details.
- **Reports and Analytics:** Provides invoice processing summaries and exportable reports.
- **System Health Monitoring:** Displays the status of application components.

##  Application Workflow

1. **Upload Invoice:** The user uploads a supplier invoice in PDF format.
2. **Extract Information:** The application extracts invoice details using PDF text extraction, OCR, and AI assistance where required.
3. **Validate Invoice:** The system checks required fields, vendor identity, duplicate status, purchase order details, tax calculations, and amount tolerance.
4. **Generate Decision:** The application displays the processing decision along with validation results and reasons.
5. **Manual Review:** Invoices requiring additional attention can be reviewed by a human reviewer, with the review action recorded separately.

**Core Principle:** AI assists with reading invoice documents, while deterministic business rules drive automated validation and decision-making.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Cloud AI Integration | Google Gemini API |
| Local AI Fallback | Ollama |
| Database | SQLite |
| Invoice Input | PDF |
| Document Processing | PDF Text Extraction and OCR |
| Data Handling | Pandas |

##  Application Pages

- **Overview:** Displays invoice processing summaries, pending attention items, recent activity, and a shortcut to process invoices.
- **Process Invoice:** Uploads and processes invoices, displaying extracted information, validation checks, workflow stages, and processing decisions.
- **Invoice History:** Searches and filters previous invoice submissions, displays processing details, and supports history export.
- **Manual Review:** Allows reviewers to inspect flagged invoices and record review decisions with supporting notes.
- **Purchase Orders:** Displays purchase order and vendor reference information used during invoice validation.
- **Reports:** Presents processing decision summaries and exportable reports.

##  AI Integration and Deployment

### Cloud Deployment – Render

The application is deployed on **Render** and uses the **Google Gemini API** for cloud-based AI invoice extraction.

API credentials are configured through deployment environment variables.

### Local AI Fallback – Ollama

For local execution, the application supports an AI fallback using **Ollama**. Ollama must be installed and running on the same machine.

The local and cloud AI configurations are separate.

##  Testing and Sample Scenarios

The `scenario_pdf/` folder contains sample invoice PDFs used to test different invoice processing scenarios.

These scenarios include:

- Happy Path
- Duplicate Invoice
- Amount Exceeds PO Tolerance
- Missing PO Number
- Scanned Invoice (OCR)
- Unapproved Vendor

The test scenarios help evaluate invoice extraction, validation, duplicate detection, purchase order matching, and exception handling.

See `UI_TEST_REPORT.md` for testing details and documented limitations.

##  Security Notes

- Store API keys and credentials in environment variables or local configuration files.
- Do not commit `.env` files or other sensitive credentials to GitHub.
- Protect invoice history and review records from unauthorized access.
- Back up the SQLite database before performing demo history resets.

##  Future Enhancements

- Improved invoice extraction for varied document layouts.
- Additional invoice validation rules.
- Enhanced reporting and analytics.
- More robust audit and review capabilities.
- Expanded integration with procurement and accounting systems.
