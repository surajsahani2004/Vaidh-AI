# Experiment notes

The figures below describe the full local application. The public repository contains no source judgments from that run. The eight fictional demo records are separate.

## Ranking quality

Both original indexes covered 244 records, 1,000,000 words and 7,679 windows. For each of ten queries, a hit required the same document, same source version and at least half the reference span. Recall counts each reference once. Reciprocal rank uses the first hit within the top five.

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 0.700 | 0.633 |
| Dense LSA | 0.600 | 0.400 |
| Hybrid | 0.700 | 0.570 |
| Hybrid + unigram reranker | 0.600 | 0.550 |
| Hybrid + bigram reranker | 0.700 | 0.545 |

The rerankers fit 48 reviewed pairs from eight case families. Two other families provided 12 validation pairs across four questions. Both feature sets tied on validation MRR across three regularization settings. The simpler model with C=0.1 won the tie. Neither model improved hybrid MRR on the ten-query benchmark. Short annotation spans and longer retrieved windows may contribute to the gap. Reranking cannot recover a passage outside its candidate pool.

On a separate three-query comparison, adding graph paths kept recall at 1.0 and reduced MRR from 0.833 to 0.750. A shared phrase could promote a less useful passage. A mention alone cannot establish agreement between judgments.

## Speed and memory

Windows 11, Python 3.12.10, CPU, 12 logical processors and 15.73 GiB of system RAM. Each variant ran three passes over ten queries. Search timings excluded index construction, question preparation, evaluation and UI. Peak working set included index construction.

| Sparse step | Mean ms | Median ms | Peak MiB |
|---|---:|---:|---:|
| Scan | 23.57 | 22.52 | 306.8 |
| Postings | 4.65 | 4.40 | 332.8 |

The two variants returned identical orders for the measured queries. Dense scoring still visits all windows.

## Meeting classification

A small BERT encoder received the target span plus up to 13 words of surrounding context on each side. Training used 3,893 spans across 80 meetings. Development macro-F1 selected epoch 8. On the same 337 evaluation spans across ten meetings, 12-class macro-F1 rose from 0.0121 with a randomly initialized classification head to 0.7730 after fine-tuning. The transcripts were synthetic and span boundaries were supplied. Some historical dates were misclassified as deadlines.

The optional training module requires PyTorch, Transformers 4.x, a local BERT checkpoint and vocabulary under `models/base/`, plus your own annotated transcripts. Keep them private. Under `data/meetings/`, the loader expects:

- `label_schema.json` with a labels array of contiguous zero-based id and name pairs.
- `meeting_manifest.jsonl` with document_id, split, project-relative path and sha256 for each UTF-8 transcript.
- `train.jsonl`, `dev.jsonl` and `public_eval.jsonl` with meeting_id, split, source_file, source_sha256 and ordered spans. Each span needs span_id, speaker, turn_id, offset_start, offset_end, text and label. End offsets are exclusive.

Use a separate workspace for training. Running `python meeting.py` writes checkpoints and predictions under `artifacts/meeting/`. This optional path is excluded from demo tests.
