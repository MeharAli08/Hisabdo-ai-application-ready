# 3 Realistic Use Cases — Smart Expense Categorization

### 1. Auto-suggest category while adding an expense (website & mobile app)
A user types "Uber ride to university" and an amount into the "Add Expense"
form. As they move to the next field, the app calls `POST /predict` and
pre-fills the category dropdown with "Transport" and shows the confidence.
If confidence is high, the user just taps "Save." If it's low, the UI shows
a small "AI isn't fully sure — please confirm" note using the
`fallback_suggestion`. This removes the single most tedious step in manual
expense tracking: picking a category every single time.

### 2. Bulk-categorizing an imported bank/CSV statement
A user connects their bank statement or uploads a CSV of the last 3 months
of transactions. The web app backend sends the whole batch to
`POST /predict-bulk` in one call. Each row comes back with a suggested
category, confidence, and — for unclear ones (e.g. "paid someone", a vague
bank memo) — a fallback suggestion flagged as needing manual review. The
user reviews only the flagged, low-confidence rows instead of categorizing
hundreds of transactions by hand.

### 3. Personal spending insights / monthly report
Once expenses are categorized, HisabDo can generate a monthly breakdown
("42% Food & Groceries, 18% Transport, ..."). Because every expense already
has a category, confidence score, and whether it was AI-suggested vs.
user-corrected, this same data doubles as training signal: corrected
low-confidence predictions become a growing, real-world labeled dataset
that a future scheduled job can use to retrain and improve the model over
time (the "next steps" item in `ARCHITECTURE.md`).
