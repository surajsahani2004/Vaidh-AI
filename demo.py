"""Local evidence search with original fictional records. No external services."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from common import digest
from core import Library, answer
from passages import OUTCOME_SEARCH, REQUEST as REQUEST_WORDS

# Synthetic examples written specifically for the public repository.
SAMPLES = [
    ("Northbay v. Reedvale", "The supplier submitted delivery receipts for three shipments. The signed delivery receipts supported the payment claim for the first two shipments only. We dismiss the appeal concerning the third shipment because the receipt was missing."),
    ("Orchid v. Driftwood", "The contract required written notice before cancellation. The cancellation notice was sent after the agreed deadline. We allow the appeal and return the dispute for a fresh hearing."),
    ("Lakefield v. Amberleaf", "The parties disputed the invoice total after a corrected statement arrived. The revised invoice included a delivery fee but did not confirm payment. We set aside the earlier order and request a reconciled ledger."),
    ("Windmill v. Stonebay", "The agreement provided for compensation for delay. The tribunal awarded compensation for delay only for the weeks covered by dated site records. We dismiss the appeal against that award."),
    ("Cobalt v. Elmport", "The arbitration clause covered disputes about warehouse storage. The claim concerned storage charges recorded before the warehouse closed. We allow the appeal on jurisdiction."),
    ("Juniper v. Ashlane", "The lease required a deposit at the start of the tenancy. The bank statement confirmed the deposit but did not identify the payer. We dismiss the appeal for lack of supporting evidence."),
    ("Willow v. Redpeak", "The parties agreed to extend the repair deadline in writing. The repair contract required a final inspection before the equipment was returned. We allow the appeal and order a second inspection."),
    ("Pearlford v. Moorland", "The court considered a request to inspect archived invoices. The confidentiality agreement allowed access to the invoices only under supervision. We dismiss the appeal against supervised inspection."),
]


def records():
    return [dict(document_id=f"demo-{i}", title=title, document_type="judgment",
                 text=text, text_sha256=digest(text.encode()), word_count=len(text.split()))
            for i, (title, text) in enumerate(SAMPLES, 1)]


@lru_cache(maxsize=1)
def index():
    return Library(records())


def research(question, method="Hybrid"):
    lib = index()
    match = lib.case_index.resolve(question)
    if match and match.reason:
        return dict(message=match.reason, results=[])
    key = match.key if match else None
    outcome = bool(key and not (set(lib.tokens(match.focus)) - REQUEST_WORDS))
    query = OUTCOME_SEARCH if outcome else (match.focus if key else question)
    ids = lib.search(query, document_id=key)[method]
    results = []
    intent = "outcome" if outcome else ("case_topic" if key else "topic")
    for item in answer(lib, query, ids, intent=intent):
        doc = lib.docs[lib.chunks[item["chunk"]][0]]
        results.append(dict(title=doc["title"], source=doc["text"], start=item["start"],
                            end=item["end"], quote=item["text"]))
    return dict(message="" if results else "Insufficient evidence in this sample library.", results=results)




class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            body = Path(__file__).with_name("index.html").read_bytes()
            mime = "text/html"
        elif url.path == "/search":
            args = parse_qs(url.query)
            question = args.get("q", [""])[0].strip()
            method = args.get("method", ["Hybrid"])[0]
            if not 1 <= len(question) <= 400 or method not in ("Sparse", "Dense", "Hybrid"):
                return self.send_error(400)
            body = json.dumps(research(question, method)).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # Avoid storing question text in HTTP logs.


if __name__ == "__main__":
    index()
    with HTTPServer(("127.0.0.1", 8501), Handler) as server:
        print("Vaidh AI running at http://127.0.0.1:8501")
        server.serve_forever()
