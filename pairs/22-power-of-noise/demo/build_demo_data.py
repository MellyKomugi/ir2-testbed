# Build demo_data.js (and the single-file demo_standalone.html) for the P5 demo page.
# Reads the frozen protocol-2 files and the testbed's BM25 run, all read-only.
# Every shipped prompt is rebuilt and its md5 compared with the stored prompt_hash;
# every output is re-parsed with the frozen parser and compared with scatter_claims.csv;
# per-cell scores and predicted-label counts are compared with score_report.txt.
# Writes only next to this script: demo_data.js, demo_standalone.html, build_report.txt.

import csv
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def find_testbed():
    # the repository root: IR2_TESTBED if set, else found from where this folder sits
    here_up = os.path.join(HERE, "..", "..", "..")
    for root in [os.environ.get("IR2_TESTBED"), here_up, os.path.join(here_up, "ir2-testbed")]:
        if root and os.path.isdir(os.path.join(root, "pairs", "22-power-of-noise", "p2")):
            return os.path.abspath(root)
    raise SystemExit("testbed not found: set IR2_TESTBED to the root of the ir2-testbed repository")


TESTBED = find_testbed()
P2 = os.path.join(TESTBED, "pairs/22-power-of-noise/p2")
TESTBED_RUN = os.path.join(TESTBED, "runs/baselines/scifact/bm25.json")
BEIR_CORPUS = os.path.join(TESTBED, "data/scifact/corpus.jsonl")

MODELS = ["phi2", "llama2"]
CELLS = ["closed_book", "gold_only", "random_k4_near", "random_k8_near",
         "bm25_k4_near", "bge_k4_near", "bm25_k4_mid", "bge_k4_mid",
         "top3_bm25", "top3_bge", "mixed_bm25", "mixed_bge"]

# frozen texts, copied verbatim from p2/method.py (PROMPTS section)
INSTRUCTION = ("You are given scientific documents and a claim. Answer SUPPORT if the "
               "documents support the claim or CONTRADICT if they contradict it. The "
               "first word of your answer must be SUPPORT or CONTRADICT, followed by "
               "\" — Document [n]\" where n is the document that justifies your answer.")
CLOSED_BOOK = ("You are given a claim. Answer SUPPORT if your knowledge supports it or "
               "CONTRADICT if it contradicts it. The first word of your answer must be "
               "SUPPORT or CONTRADICT.")
ECHO = r"support\s*[|/—–-]?\s*contradict"

# pairs of claims with opposite truth on the same evidence, checked by hand:
# five strict negations, and the failure claim with its sister (same evidence sentence)
PAIRS = [("248", "249"), ("129", "130"), ("532", "533"), ("1335", "1336"),
         ("218", "219"), ("51", "53")]

STOP = {"the", "and", "are", "for", "with", "that", "this", "than", "from", "not",
        "have", "has", "its", "into", "can", "may", "does", "more", "less"}


def split_id(pid):
    # passage ids are "doc:a-b", sentences [a, b) with b excluded
    doc, span = pid.split(":")
    a, b = span.split("-")
    return doc, int(a), int(b)


def build_prompt(text, pids, titles, sentences):
    if not pids:
        return CLOSED_BOOK + f"\nClaim: {text}\nAnswer:"
    lines = []
    for n, pid in enumerate(pids, 1):
        doc, a, b = split_id(pid)
        title = " ".join(titles[doc].split())
        body = " ".join(" ".join(sentences[doc][a:b]).split())
        lines.append(f"Document [{n}](Title: {title}) {body}")
    return INSTRUCTION + "\nDocuments:\n" + "\n".join(lines) + f"\nClaim: {text}\nAnswer:"


def parse_output(text):
    text = re.sub(ECHO, " ", text, count=1, flags=re.I)
    label = None
    m = re.search(r"support|contradict|refute", text, re.I)
    if m:
        label = "SUPPORT" if m.group(0).lower() == "support" else "CONTRADICT"
    cites = []
    for c in re.finditer(r"\[(\d+)\]|document\s+(\d+)", text, re.I):
        cites.append(int(c.group(1) or c.group(2)))
    return label, cites


def words(text):
    return {w for w in re.findall(r"[a-z0-9α-ω]+", text.lower()) if len(w) > 2 and w not in STOP}


report = []


def log(line):
    print(line)
    report.append(line)


# ---- claims: the 188 labelled ones (evidence keys are the golds), and the 112 others
claims = {}
others = {}
with open(os.path.join(P2, "data/claims_dev.jsonl")) as f:
    for line in f:
        c = json.loads(line)
        if not c["evidence"]:
            others[str(c["id"])] = c["claim"]
            continue
        labels = {e["label"] for ent in c["evidence"].values() for e in ent}
        assert len(labels) == 1
        claims[str(c["id"])] = {"text": c["claim"], "label": labels.pop(),
                                "golds": list(c["evidence"]),
                                "sets": {doc: [e["sentences"] for e in ent]
                                         for doc, ent in c["evidence"].items()}}
assert len(claims) == 188 and len(others) == 112
log(f"claims: {len(claims)} labelled dev claims, {len(others)} without a label")


def holds_evidence(cid, pid):
    # True when the passage contains at least one COMPLETE annotated evidence set
    doc, a, b = split_id(pid)
    return any(all(a <= i < b for i in s) for s in claims[cid]["sets"].get(doc, []))


# ---- corpus: sentences from the AI2 file, titles from the testbed's BEIR file
sentences = {}
with open(os.path.join(P2, "data/corpus.jsonl")) as f:
    for line in f:
        d = json.loads(line)
        sentences[str(d["doc_id"])] = d["abstract"]
titles = {}
with open(BEIR_CORPUS) as f:
    for line in f:
        d = json.loads(line)
        titles[d["_id"]] = d.get("title", "")
log(f"corpus: {len(sentences)} abstracts, {len(titles)} titles")

# ---- scatter join: authoritative pred/correct per (model, v3 cell, claim)
scat = {}
ranks = {}
with open(os.path.join(P2, "scatter_claims.csv")) as f:
    for r in csv.DictReader(f):
        if r["folder"] != "v3" or r["cell"] not in CELLS:
            continue
        scat[(r["model"], r["cell"], r["claim_id"])] = (r["pred"], r["correct"])
        ranks[r["claim_id"]] = (int(float(r["rank_bm25"])), int(float(r["rank_bge"])))
assert len(scat) == len(MODELS) * len(CELLS) * 188
log(f"scatter rows joined: {len(scat)}")

# ---- the testbed's own BM25 run: rank of the evidence abstract (0 = beyond the run)
tb_run = json.load(open(TESTBED_RUN))
tb_rank = {}
for cid, c in claims.items():
    ranked = sorted(tb_run[cid], key=lambda d: -tb_run[cid][d])
    tb_rank[cid] = next((i + 1 for i, d in enumerate(ranked) if d in c["golds"]), 0)
first = sum(r == 1 for r in tb_rank.values())
in3 = sum(0 < r <= 3 for r in tb_rank.values())
log(f"testbed BM25 run: evidence abstract ranked first for {first}/188, in the top-3 for {in3}/188")

# ---- generations: read, verify hash, re-parse, join
cells_out = {m: {c: {} for c in CELLS} for m in MODELS}
need_pids = set()
hash_ok = 0
for m in MODELS:
    for cell in CELLS:
        rows = {}
        with open(os.path.join(P2, "generations", m, "v3", cell + ".jsonl")) as f:
            for line in f:
                d = json.loads(line)
                if d["claim_id"] in claims and d["claim_id"] not in rows:
                    rows[d["claim_id"]] = d
        assert len(rows) == 188, (m, cell, len(rows))
        for cid, d in rows.items():
            mapping = d.get("mapping") or {}
            pids = [mapping[str(n)] for n in range(1, len(mapping) + 1)]
            prompt = build_prompt(claims[cid]["text"], pids, titles, sentences)
            assert hashlib.md5(prompt.encode()).hexdigest() == d["prompt_hash"], (m, cell, cid)
            hash_ok += 1
            # no v3 output echoes the template pair (the page highlights the first label)
            assert not re.search(ECHO, d["output"], re.I), (m, cell, cid)
            label, cites = parse_output(d["output"])
            pred, ok = scat[(m, cell, cid)]
            assert (label or "None") == pred, (m, cell, cid, label, pred)
            assert int(ok) == int(pred == claims[cid]["label"]), (m, cell, cid)
            golds = claims[cid]["golds"]
            gpos = [n + 1 for n, p in enumerate(pids) if split_id(p)[0] in golds]
            # which shown passages hold the proof: always the injected window in the
            # oracle cells; in top-3 cells the abstract enters by its best-matching window
            epos = [n + 1 for n, p in enumerate(pids) if holds_evidence(cid, p)]
            if cell == "gold_only":
                assert gpos == [1]
            elif cell.endswith("_near"):
                assert gpos == [len(pids)], (m, cell, cid, gpos)
            elif cell.endswith("_mid"):
                assert gpos == [(len(pids) - 1) // 2 + 1], (m, cell, cid, gpos)
            if cell.endswith(("_near", "_mid")) or cell == "gold_only":
                assert epos == gpos, (m, cell, cid, gpos, epos)
            need_pids.update(pids)
            cells_out[m][cell][cid] = {"o": d["output"], "m": pids, "p": pred,
                                       "k": int(ok), "c": cites, "g": gpos, "e": epos}
log(f"prompt hashes rebuilt and verified: {hash_ok}/{len(MODELS) * len(CELLS) * 188}")
log("every output re-parsed == scatter_claims.csv; the oracle window always holds the proof")

# ---- top3 cells are the run's top 3 (best ranked last); mixed = 6 random + that top 3
for eng in ("bm25", "bge"):
    run = json.load(open(os.path.join(P2, f"{eng}_run.json")))
    best = json.load(open(os.path.join(P2, f"{eng}_best_passage.json")))
    for cid in claims:
        expect = [best[cid][a] for a in reversed(list(run[cid])[:3])]
        for m in MODELS:
            assert cells_out[m][f"top3_{eng}"][cid]["m"] == expect
            mixed = cells_out[m][f"mixed_{eng}"][cid]["m"]
            assert len(mixed) == 9 and mixed[6:] == expect, (eng, cid)
            assert not any(split_id(p)[0] in claims[cid]["golds"] for p in mixed[:6])
    retrieved = sum(bool(cells_out["phi2"][f"top3_{eng}"][cid]["g"]) for cid in claims)
    readable = sum(bool(cells_out["phi2"][f"top3_{eng}"][cid]["e"]) for cid in claims)
    log(f"top3_{eng}: evidence abstract in the top-3 for {retrieved}/188; "
        f"a complete evidence set in the shown window for {readable}/188")
    if eng == "bm25":
        assert (retrieved, readable) == (161, 121)   # 161/188 and the 64 % covariate
    else:
        assert retrieved == 170

# ---- per-cell scores and predicted-label counts, checked against score_report.txt
ref = {}
model = None
for line in open(os.path.join(P2, "score_report.txt")):
    mline = re.match(r"== (\w+) ==", line)
    if mline:
        model = mline.group(1)
    mm = re.match(r"v3\s+(\S+)\s+n 188\s+acc ([\d.]+)\s+bal ([\d.]+).*?"
                  r"predS\s+(\d+)\s+predC\s+(\d+)", line)
    if mm and model in MODELS:
        ref[(model, mm.group(1))] = (float(mm.group(2)), float(mm.group(3)),
                                     int(mm.group(4)), int(mm.group(5)))
stats = {}
for m in MODELS:
    for cell in CELLS:
        rows = cells_out[m][cell]
        s_ok = sum(r["k"] for cid, r in rows.items() if claims[cid]["label"] == "SUPPORT")
        c_ok = sum(r["k"] for cid, r in rows.items() if claims[cid]["label"] == "CONTRADICT")
        bal = (s_ok / 124 + c_ok / 64) / 2
        acc = (s_ok + c_ok) / 188
        n_s = sum(r["p"] == "SUPPORT" for r in rows.values())
        n_c = sum(r["p"] == "CONTRADICT" for r in rows.values())
        racc, rbal, rs, rc = ref[(m, cell)]
        assert abs(bal - rbal) < 0.0006 and abs(acc - racc) < 0.0006, (m, cell)
        assert (n_s, n_c) == (rs, rc), (m, cell, n_s, n_c, rs, rc)
        stats[f"{m}_{cell}"] = {"bal": round(bal, 3), "s": n_s, "c": n_c,
                                "sok": s_ok, "cok": c_ok}
log(f"scores and predicted-label counts == score_report.txt for {len(stats)} cells")

# ---- pairs of opposite claims
log("pairs of opposite claims (hand-checked):")
pair_of = {}
for a, b in PAIRS:
    assert claims[a]["label"] != claims[b]["label"]
    assert set(claims[a]["golds"]) & set(claims[b]["golds"])
    log(f"  {a} {claims[a]['label'][:4]}: {claims[a]['text']}")
    log(f"  {b} {claims[b]['label'][:4]}: {claims[b]['text']}")
    pair_of[a] = b
    pair_of[b] = a

# ---- assemble
docs = {}
passages = {}
for pid in sorted(need_pids):
    doc, a, b = split_id(pid)
    docs[doc] = " ".join(titles[doc].split())
    passages[pid] = [" ".join(s.split()) for s in sentences[doc][a:b]]
claims_out = {}
for cid, c in claims.items():
    for doc in c["golds"]:
        docs[doc] = " ".join(titles[doc].split())
    # in a retrieved window without the proof, the sentence that shares most words
    # with the claim (what a lexical first stage matched on); ties go to the first
    match = {}
    cw = words(c["text"])
    for m in MODELS:
        for cell in ("top3_bm25", "top3_bge"):
            row = cells_out[m][cell][cid]
            for n in row["g"]:
                if n not in row["e"]:
                    pid = row["m"][n - 1]
                    scores = [len(cw & words(s)) for s in passages[pid]]
                    match[pid] = scores.index(max(scores))
    claims_out[cid] = {"t": c["text"], "lab": c["label"], "golds": c["golds"],
                       "ev": {doc: sorted({i for s in sets for i in s})
                              for doc, sets in c["sets"].items()},
                       "rb": ranks[cid][0], "rg": ranks[cid][1],
                       "tb": tb_rank[cid]}
    if match:
        claims_out[cid]["match"] = match
    if cid in pair_of:
        claims_out[cid]["pair"] = pair_of[cid]
log(f"passages embedded: {len(passages)}; abstracts titled: {len(docs)}")

data = {"claims": claims_out, "others": others, "docs": docs, "passages": passages,
        "cells": cells_out, "stats": stats,
        "meta": {"built": "2026-12-01", "hashes": hash_ok, "testbed_first": first,
                 "testbed_top3": in3, "instruction": INSTRUCTION, "closed_book": CLOSED_BOOK}}
payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
out = os.path.join(HERE, "demo_data.js")
with open(out, "w") as f:
    f.write("window.DEMO = " + payload + ";\n")
log(f"wrote demo_data.js: {os.path.getsize(out) / 1e6:.1f} MB")

# ---- single-file version: the data inlined (the safest thing to open on Friday)
page = os.path.join(HERE, "demo.html")
if os.path.exists(page):
    html = open(page).read()
    tag = '<script src="demo_data.js"></script>'
    assert tag in html
    alone = html.replace(tag, "<script>window.DEMO = " + payload.replace("</", "<\\/") + ";</script>")
    assert "url(" not in alone and "http" not in alone.split("<script>")[0]      # nothing left to fetch
    with open(os.path.join(HERE, "demo_standalone.html"), "w") as f:
        f.write(alone)
    size = os.path.getsize(os.path.join(HERE, "demo_standalone.html")) / 1e6
    log(f"wrote demo_standalone.html: {size:.1f} MB")

with open(os.path.join(HERE, "build_report.txt"), "w") as f:
    f.write("\n".join(report) + "\n")
