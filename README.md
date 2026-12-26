# Vaidh AI

**Local legal evidence search · Python · BM25 · Latent semantic analysis**

Vaidh returns short quotations with links back to their source text. Try a question about a payment claim, open the highlighted sentence, then change one party's name in a case query to see the system decline a weak match.

This portfolio edition runs on **eight fictional judgments** written for this demo. It includes selected research code from a larger local application. The original evaluation corpus, client files, model weights and assessment materials are excluded. No account, GPU or API key is needed for the demo.

## Screenshots

**Full local app** · The original Vaidh workspace searches 244 records across one million words. The public demo below uses eight fictional judgments and a simpler interface.

![Vaidh AI homepage with legal research suggestions and six workspace sections](docs/homepage.webp)

### Public demo

**Payment evidence** · Hybrid search finds the sentence supporting the claim. Expand the source to see the quotation highlighted in context.

![Payment claim with the matching sentence highlighted in Northbay v. Reedvale](docs/evidence.png)

| Named case · BM25 | Unknown case · Dense LSA |
| --- | --- |
| [![The court’s decision on the third shipment](docs/decision.png)](docs/decision.png) | [![Vaidh declines to quote an unrelated judgment for Moon v. Mars](docs/unknown.png)](docs/unknown.png) |

## Run locally

Use Python 3.12. From the repository root in Windows PowerShell, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe demo.py
```

On Linux or macOS:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python demo.py
```

Open [127.0.0.1:8501](http://127.0.0.1:8501). Stop the local server with Ctrl+C. The demo works offline after installation. Use only fictional questions. The local HTTP server is for development.

## Try three searches

| Question | What to check |
|---|---|
| What evidence supported the payment claim? | The receipt passage limits the claim to two shipments. Open the citation to see the source. |
| What did the court decide in Northbay v. Reedvale? | The selected sentence comes from the matching judgment. |
| What did the court decide in Northbay v. Mars? | The second party is missing from the index, so the assistant should decline to answer. |

## Retrieval pipeline

```mermaid
flowchart TD
    Q[Question] --> M{Named case?}
    M -->|Unmatched or ambiguous| A[Ask for better evidence]
    M -->|Matched| S[Restrict to one document]
    M -->|Topic| P[Search all sample records]
    P --> B[BM25 postings]
    P --> L[TF-IDF and truncated SVD]
    S --> B
    S --> L
    B --> F[Reciprocal rank fusion]
    L --> F
    F --> E{Supported sentence?}
    E -->|Yes| C[Quote with source offsets]
    E -->|No| A
```

- [Case lookup](case_lookup.py) checks names, aliases, citations and years. An unknown named case cannot fall back to a generic search.
- [Retrieval](core.py) verifies document hashes and slices 200-word windows with 70 words of overlap. The demo adapts the SVD dimension to the corpus size. Hybrid search combines ranks using a constant of 60.
- [BM25](sparse.py) uses positive inverse document frequencies for the small demo. Tests compare the posting lists against a direct scan.
- [Evidence selection](passages.py) filters headers, removes near-duplicates and preserves character offsets. The answer is an extract. Heuristics can miss paraphrases, select an incomplete explanation or abstain on a valid question.
- [Reranking](ranker.py) implements logistic regression on token overlap, cosine similarity and number coverage, optionally adding bigram overlap. The tests fit a tiny synthetic example. The demo search modes run without a pretrained reranker.
- [Meeting classification](meeting.py) shows the separate local BERT training workflow. It is reference code that requires additional inputs. See [experiment notes](EXPERIMENTS.md).

## What the full project measured

In the original Windows experiment, moving the sparse step from a scan to posting lists reduced mean hybrid latency from **23.57 to 4.65 ms** while preserving the measured candidate order. Peak memory rose from **306.8 to 332.8 MiB**. BM25 alone gave the best MRR on the small retrieval benchmark. [Measurements and limitations](EXPERIMENTS.md) explain the trade-offs.

These results refer to the original corpus. The public demo exercises the retrieval workflow on different data and cannot reproduce those figures.

## Scope and authorship

Project by **Suraj Chandraram Sahani**. The larger application also explored bilingual OCR, payment comparisons, evidence graphs and meeting minutes. This public demo focuses on finding and verifying source passages. Synthetic examples are for software testing and carry no legal authority.

OpenAI Codex and ChatGPT assisted with development, proposed annotations, testing, documentation and preparation of this public edition. The original training examples were reviewed manually.
