"""Contextual span classification. The annotation labels are never tokenized."""
import os
import random
import time

from common import DATA, OUT, ROOT, digest, matter, read, rows, save

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
BASE = ROOT / "models/base"
DIR = OUT / "meeting"
TRAINED = DIR / "best"
LABELS = [r["name"] for r in sorted(read(DATA / "meetings/label_schema.json")["labels"], key=lambda r:r["id"])]
SEED = 42
BATCH = 48
MAX_LEN = 80
EPOCHS = 9
LR = 0.0002


def load_split(split, client=None):
    manifest = {r["document_id"]: r for r in rows("meetings/meeting_manifest.jsonl")}
    out = []
    for item in rows(f"meetings/{split}.jsonl"):
        mid = item["meeting_id"]
        record = manifest[mid]
        if client is not None and record["matter_id"] != matter(client):
            continue
        if record["split"] != split or item["split"] != split or record["path"] != item["source_file"]:
            raise ValueError("Meeting source or split mismatch")
        path = (ROOT / record["path"]).resolve()
        if not path.is_relative_to(DATA / "meetings"):
            raise PermissionError("Invalid transcript path")
        raw = path.read_bytes()
        if not digest(raw) == item["source_sha256"] == record["sha256"]:
            raise ValueError("Transcript changed")
        text = raw.decode("utf8")
        end = 0
        for span in item["spans"]:
            a, b = span["offset_start"], span["offset_end"]
            if not end <= a < b <= len(text) or span["text"] != text[a:b]:
                raise ValueError("Span does not match the source")
            end = b
            # Target is segment A. The nearest source words on either side are segment B.
            left = " ".join(text[:a].split()[-13:])
            right = " ".join(text[b:].split()[:13])
            out.append(dict(meeting_id=mid, source_sha256=record["sha256"], span_id=span["span_id"],
                speaker=span["speaker"], turn_id=span["turn_id"], text=text[a:b], start=a, end=b,
                context=left + " [MASK] " + right, **({"gold": span["label"]} if client is None else {})))
    return out


def encode(tokenizer, samples):
    return tokenizer([s["text"] for s in samples], [s["context"] for s in samples],
                     truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")


def infer(model, tokens):
    import torch
    model.eval()
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(tokens["input_ids"]), BATCH):
            logits = model(**{k:v[i:i+BATCH] for k,v in tokens.items()}).logits
            predictions.extend(LABELS[j] for j in logits.argmax(dim=1).tolist())
    return predictions


def metrics(samples, predictions):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, n = precision_recall_fscore_support([s["gold"] for s in samples], predictions,
                                                labels=LABELS, zero_division=0)
    return dict(macro_f1=float(f.mean()), spans=len(samples),
        classes=[dict(label=l, precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), count=int(n[i]))
                 for i,l in enumerate(LABELS)])


def load_local():
    import torch
    from transformers import BertForSequenceClassification, BertTokenizerFast
    torch.set_num_threads(4)
    model = BertForSequenceClassification.from_pretrained(TRAINED, local_files_only=True)
    if [model.config.id2label[i] for i in range(len(LABELS))] != LABELS:
        raise ValueError("Trained label mapping changed")
    return model, BertTokenizerFast.from_pretrained(TRAINED, local_files_only=True)


def train():
    import torch
    from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup
    started = time.perf_counter()
    torch.set_num_threads(4)
    random.seed(SEED)
    torch.manual_seed(SEED)
    train_set, dev, public = [load_split(k) for k in ("train","dev","public_eval")]
    seen = set()
    for samples in (train_set, dev, public):
        ids = {(s["meeting_id"], s["source_sha256"]) for s in samples}
        if not ids or seen.intersection({v for pair in ids for v in pair}):
            raise ValueError("Meeting split leakage or wrong count")
        seen.update(v for pair in ids for v in pair)
    tokenizer = BertTokenizerFast(vocab_file=str(BASE / "vocab.txt"), do_lower_case=True)
    model = BertForSequenceClassification.from_pretrained(BASE, local_files_only=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l:i for i,l in enumerate(LABELS)})
    before = model.bert.encoder.layer[0].attention.self.query.weight.detach().clone()
    train_x, dev_x, eval_x = [encode(tokenizer, samples) for samples in (train_set,dev,public)]
    labels = torch.tensor([LABELS.index(s["gold"]) for s in train_set])
    initial = infer(model, eval_x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train_set)+BATCH-1)//BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, steps//10, steps)
    history = []
    best = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = 0
        for indices in torch.randperm(len(train_set)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**{k:v[indices] for k,v in train_x.items()}, labels=labels[indices]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(indices)
        dev_pred = infer(model, dev_x)
        f = metrics(dev, dev_pred)["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=total/len(train_set), dev_macro_f1=f,
                            seconds=time.perf_counter()-started))
        print(history[-1], flush=True)
        save(DIR / "training.json", history)
        if f > best:
            best, chosen = f, epoch
            model.save_pretrained(TRAINED, safe_serialization=True)
            tokenizer.save_pretrained(TRAINED)
            save(DIR / "dev_predictions.jsonl", [dict(meeting=s["meeting_id"], span=s["span_id"],
                gold=s["gold"], prediction=l) for s,l in zip(dev,dev_pred)])
    model, tokenizer = load_local()
    if torch.equal(before, model.bert.encoder.layer[0].attention.self.query.weight):
        raise RuntimeError("Pretrained weights unchanged")
    tuned = infer(model, eval_x)
    for name, pred in [("initial", initial), ("tuned", tuned)]:
        save(DIR / f"{name}_predictions.jsonl", [dict(meeting=s["meeting_id"], span=s["span_id"],
             start=s["start"], end=s["end"], gold=s["gold"], prediction=l)
             for s,l in zip(public, pred, strict=True)])
    report = dict(initial=metrics(public, initial), tuned=metrics(public, tuned), epoch=chosen,
                  history=history, seed=SEED, lr=LR, batch=BATCH, max_len=MAX_LEN, pretrained_updated=True,
                  checkpoint=digest((TRAINED / "model.safetensors").read_bytes()),
                  elapsed_seconds=time.perf_counter()-started)
    save(DIR / "metrics.json", report)
    print(chosen, report["initial"]["macro_f1"], report["tuned"]["macro_f1"])


if __name__ == "__main__":
    train()
