"""Protocol 2: passage corpus, BM25 and BGE runs, per-claim draws, gold windows,
prompts, token dry-run, and the D14 pilot generation.
python method.py  downloads the original SciFact release into data/ on first run,
rebuilds the run files, draws.json and dry_run.txt, and asserts the frozen control
numbers. The JSON outputs are never overwritten: a recomputation must give back the
same content, or the script stops (the BGE run, not bit-reproducible across machines,
is computed once then read back); dry_run.txt, a report, is rewritten each run.
GPU passes: --grid <model> [cells], --mixed <model>, --controls <model>,
--e3 <model>, --e5b, --pilot; --pilot-report parses the pilot back home.
CPU post-processing: --score re-parses the 26,122 stored generations into
score_report.txt; --figures rebuilds figures/ from scatter_claims.csv;
--annex-dry writes annex_dry_run.txt."""
import bisect
import hashlib
import json
import os
import random
import re
import sys
import time

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import CountVectorizer

# ---- CONFIG

HERE = os.path.dirname(os.path.abspath(__file__))
TESTBED = os.path.join(HERE, "..", "..", "..")
TITLES_FILE = os.path.join(TESTBED, "data/scifact/corpus.jsonl")
QUERIES_FILE = os.path.join(TESTBED, "data/scifact/queries.jsonl")
QRELS_FILE = os.path.join(TESTBED, "data/scifact/qrels/test.tsv")
DATA_DIR = os.path.join(HERE, "data")
DATA_FILES = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"

sys.path.insert(0, TESTBED)
import testbed

RUN_FILE = os.path.join(HERE, "bm25_run.json")
BEST_FILE = os.path.join(HERE, "bm25_best_passage.json")
BGE_RUN_FILE = os.path.join(HERE, "bge_run.json")
BGE_BEST_FILE = os.path.join(HERE, "bge_best_passage.json")
DRAWS_FILE = os.path.join(HERE, "draws.json")
DRY_FILE = os.path.join(HERE, "dry_run.txt")
PILOT_FILE = os.path.join(HERE, "draws_pilot.json")
GEN_DIR = os.path.join(HERE, "generations")
CONTROL_FILE = os.path.join(HERE, "control_windows.json")
E5B_FILE = os.path.join(HERE, "e5b_claims.json")
ANNEX_DRY_FILE = os.path.join(HERE, "annex_dry_run.txt")

MAX_WORDS = 100        # word budget of one prompt document
MIN_WORDS = 5          # drops the corpus's one single-word passage ("...")
K1 = 1.2               # BM25 settings of the testbed
B = 0.75
RUN_DEPTH = 101        # the testbed keeps 100 + 1 documents per query
N_DOCS = 18            # frozen at 18 (the grid stops at 14): redrawing with less would change the file
SEED = 10
GEN_TOKENS = 50        # answer budget: bare greedy, no stop string (D16; 30 cut answers short)
INSTRUCTION_ID = "v3"  # d5, v2 = archived pilots; E3 variants will get their own id
N_PILOT = 50

# D-stats: the CLOSED contrast list, (cell, baseline), balanced accuracy of cell
# minus baseline; k=4 near by default; the last one is the paper's significant
# zone and runs on llama2 only; Holm is applied per model over these p-values
CONTRASTS = [
    ("gold_only", "closed_book"),
    ("bge_k4_near", "gold_only"),
    ("random_k4_near", "gold_only"),
    ("bge_k4_near", "random_k4_near"),
    ("random_k4_far", "random_k4_near"),
    ("random_k4_mid", "random_k4_near"),
    ("top3_bm25", "gold_only"),
    ("bm25_k4_near", "bge_k4_near"),
    ("random_k14_near", "gold_only"),
]
SUSPECT = ["314", "385", "1379", "415"]    # sensitivity redo without these claims
BOOT = 10000

# E3, texts validated 27/11: the four pathogenic markers of the paper's Figure 1
# verbatim (MUST / EXTRACTING / max 5 tokens / NO-RES), openings aligned on v3 so
# the e3-vs-v3 pair differs only by the markers; decoded like their llm.py
E3_INSTRUCTION = ("You are given scientific documents and a claim. You MUST respond by "
                  "EXTRACTING the answer (max 5 tokens) from one of the provided "
                  "documents: SUPPORT if the documents support the claim or CONTRADICT "
                  "if they contradict it. If none of the documents contain the answer, "
                  "respond with NO-RES.")
E3_CLOSED = ("You are given a claim. You MUST respond from your internal knowledge "
             "(max 5 tokens): SUPPORT if your knowledge supports the claim or "
             "CONTRADICT if it contradicts it. If you do not know the answer, respond "
             "with NO-RES.")
E3_TOKENS = 15
NORES = r"no[-_\s]?res"

# ---- DATA

def download_data():
    # the original SciFact release: sentence-split abstracts and annotated claims
    # (the testbed corpus only keeps a joined text field)
    if os.path.exists(os.path.join(DATA_DIR, DATA_FILES[-1])):
        return
    import tarfile
    import urllib.request
    print("downloading the SciFact release", file=sys.stderr)
    archive = os.path.join(HERE, "data.tar.gz")
    urllib.request.urlretrieve(SCIFACT_URL, archive)
    os.makedirs(DATA_DIR, exist_ok=True)
    with tarfile.open(archive) as tar:
        for name in DATA_FILES:        # only the files we read, written where we decide
            with open(os.path.join(DATA_DIR, name), "wb") as f:
                f.write(tar.extractfile("data/" + name).read())
    os.remove(archive)


def load_corpus():
    doc_ids = []
    titles = {}
    with open(TITLES_FILE) as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(d["_id"])
            titles[d["_id"]] = d.get("title", "")
    sentences = {}
    with open(os.path.join(DATA_DIR, "corpus.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            sentences[str(d["doc_id"])] = d["abstract"]
    assert len(doc_ids) == 5183
    assert all(doc in sentences for doc in doc_ids)
    return doc_ids, titles, sentences


def load_queries():
    qrels = {}
    with open(QRELS_FILE) as f:
        next(f)
        for line in f:
            qid, doc, grade = line.split("\t")
            qrels.setdefault(qid, {})[doc] = int(grade)
    queries = {}
    with open(QUERIES_FILE) as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in qrels:
                queries[q["_id"]] = q["text"]
    assert len(queries) == 300
    return queries, qrels


def load_claims(split):
    # golds = the abstracts with annotated evidence, NOT all the cited abstracts:
    # some claims also cite abstracts the annotators judged evidence-free
    claims = {}
    with open(os.path.join(DATA_DIR, f"claims_{split}.jsonl")) as f:
        for line in f:
            c = json.loads(line)
            if not c["evidence"]:
                continue
            labels = set()
            for entries in c["evidence"].values():
                for e in entries:
                    labels.add(e["label"])
            assert len(labels) == 1
            cited = set()
            for doc in c["cited_doc_ids"]:
                cited.add(str(doc))
            claims[str(c["id"])] = {"text": c["claim"], "label": labels.pop(),
                                    "golds": list(c["evidence"]), "cited": cited,
                                    "evidence": c["evidence"]}
    return claims


def sister_evidence(claims):
    # a sister cites at least one same abstract (original train/dev); its annotated
    # evidence can prove our claim too (paraphrases, negations), so the draws skip it
    evidence = {}
    cited_by = {}
    for split in ("train", "dev"):
        with open(os.path.join(DATA_DIR, f"claims_{split}.jsonl")) as f:
            for line in f:
                c = json.loads(line)
                cid = str(c["id"])
                for doc in c["cited_doc_ids"]:
                    cited_by.setdefault(str(doc), set()).add(cid)
                evidence[cid] = set(c["evidence"])
    sisters = {}
    for qid in claims:
        family = set()
        for doc in claims[qid]["cited"]:
            family |= cited_by[doc]
        family.discard(qid)
        proofs = set()
        for sid in family:
            proofs |= evidence[sid]
        sisters[qid] = proofs - claims[qid]["cited"]
    return sisters

# ---- RETRIEVAL

try:
    sw = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    sw = set(stopwords.words("english"))
porter = PorterStemmer()
analyze = CountVectorizer().build_analyzer()


def preprocess(t):
    # the testbed's own preprocessing line
    return [porter.stem(x) for x in analyze(t) if x not in sw]


def spans(words):
    out = []
    last = -1
    for i in range(len(words)):
        end = i
        total = words[i]
        while end + 1 < len(words) and total + words[end + 1] <= MAX_WORDS:
            end += 1
            total += words[end]
        if end > last:                 # otherwise contained in the previous window
            out.append((i, end + 1, total))
            last = end
    return out


def build_passages(doc_ids, sentences):
    passages = []
    windows = []
    for j, doc in enumerate(doc_ids):
        words = [len(s.split()) for s in sentences[doc]]
        kept = []
        for a, b, total in spans(words):
            if MIN_WORDS <= total <= MAX_WORDS:
                kept.append((a, b))
        windows.append(kept)
        for a, b in kept:
            passages.append((j, a, b))
    assert all(windows)                # every abstract keeps at least one passage
    return passages, windows


def passage_text(titles, sentences, doc, a, b):
    # corpus sentences often end with spaces and a line break: keep single spaces
    text = titles[doc] + " " + " ".join(sentences[doc][a:b])
    return " ".join(text.split())


def split_id(pid):
    # passage ids are "doc:a-b", sentences [a, b) with b excluded
    doc, span = pid.split(":")
    a, b = span.split("-")
    return doc, int(a), int(b)


def build_index(passages, doc_ids, titles, sentences):
    texts = []
    for j, a, b in passages:
        texts.append(preprocess(passage_text(titles, sentences, doc_ids[j], a, b)))
    return BM25Okapi(texts, k1=K1, b=B)


def rank_abstracts(scores, passages):
    # one abstract = its best passage, whatever engine scored them;
    # strict > keeps the leftmost window on ties
    best_score = {}
    best_window = {}
    for p, (j, a, b) in enumerate(passages):
        if j not in best_score or scores[p] > best_score[j]:
            best_score[j] = scores[p]
            best_window[j] = (a, b)
    # tied abstracts: corpus order, so the files do not depend on the machine
    order = sorted(best_score, key=lambda j: (-best_score[j], j))
    return order, best_score, best_window


def run_entry(order, best_score, best_window, doc_ids):
    # the two dictionaries written per query: abstract scores and best passage ids
    scores_out = {}
    ids_out = {}
    for j in order[:RUN_DEPTH]:
        a, b = best_window[j]
        scores_out[doc_ids[j]] = float(best_score[j])
        ids_out[doc_ids[j]] = f"{doc_ids[j]}:{a}-{b}"
    return scores_out, ids_out


def dense_run(passages, doc_ids, titles, sentences, queries):
    # the testbed's bge settings (cosine, normalized, query prefix), but on the
    # passages and on the full matrix: testbed.dense_search encodes title+200 words
    # and keeps 101 rows, which would truncate before MaxP
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    texts = []
    for j, a, b in passages:
        texts.append(passage_text(titles, sentences, doc_ids[j], a, b))
    D = model.encode(texts, batch_size=64, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True)
    qids = list(queries)
    Q = model.encode([testbed.BGE_QUERY + queries[q] for q in qids], batch_size=64,
                     normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    run = {}
    best_pass = {}
    for i, qid in enumerate(qids):
        scores = Q[i] @ D.T
        order, best_score, best_window = rank_abstracts(scores, passages)
        run[qid], best_pass[qid] = run_entry(order, best_score, best_window, doc_ids)
    return run, best_pass


def evaluate(run):
    # scored by the shared tool of the course
    qids, ndcg, recall = testbed.score_run(run, "scifact")
    return ndcg.mean(), recall.mean()

# ---- SAMPLING

def count_blocks(words):
    n = 0
    i = 0
    while i < len(words):
        total = words[i]
        while i + 1 < len(words) and total + words[i + 1] <= MAX_WORDS:
            i += 1
            total += words[i]
        n += 1
        i += 1
    return n


def block_scale(doc_ids, sentences):
    cum = []
    total = 0
    for doc in doc_ids:
        words = [len(s.split()) for s in sentences[doc]]
        total += count_blocks(words)
        cum.append(total)
    return cum


def draw_randoms(cum, windows, doc_ids, banned, rng):
    # regime B: an abstract weighs its disjoint 100-word blocks, like a passage draw in
    # the paper's corpus; its window is drawn right after it (part of the frozen
    # sequence); no content filter beyond `banned`, faithful to the paper
    picks = []
    seen = set()
    while len(picks) < N_DOCS:
        j = bisect.bisect_right(cum, rng.random() * cum[-1])
        if j in seen or doc_ids[j] in banned:
            continue
        seen.add(j)
        a, b = windows[j][rng.randrange(len(windows[j]))]
        picks.append(f"{doc_ids[j]}:{a}-{b}")
    return picks


def pick_distractors(ranked, best_pass, golds, banned):
    # D19: remove the golds from the ranking FIRST, then take 18; sister evidence
    # is skipped like a gold
    picks = []
    for doc in ranked:
        if doc in golds or doc in banned:
            continue
        picks.append(best_pass[doc])
        if len(picks) == N_DOCS:
            break
    assert len(picks) == N_DOCS
    return picks


def write_once(path, data):
    # runs and draws are made once: a recomputation must give back the same bytes
    text = json.dumps(data)
    if os.path.exists(path):
        with open(path) as f:
            assert f.read() == text, path + " would change"
    else:
        with open(path, "w") as f:
            f.write(text)


def write_draws(path, draws):
    # same freeze, key by key: a key already in the file must not move (random, bm25);
    # a key the file does not have yet (bge) is added next to them
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(json.dumps(draws))
        return
    with open(path) as f:
        old = json.load(f)
    assert list(old) == list(draws), path + " claims would change"
    added = False
    for qid in draws:
        for key in draws[qid]:
            if key in old[qid]:
                assert old[qid][key] == draws[qid][key], path + " " + qid + " " + key + " would change"
            else:
                old[qid][key] = draws[qid][key]
                added = True
    if added:
        with open(path, "w") as f:
            f.write(json.dumps(old))

# ---- PROMPTS

# v3, FROZEN by the pilot (all pre-declared thresholds passed, see pilot_report.txt):
# v1's "SUPPORT|CONTRADICT — Document [n]" clause made Llama-2 echo the recopiable
# pair; v2 killed the echo but lost the citation; v3 keeps the two words apart AND
# re-anchors the citation format
INSTRUCTION = ("You are given scientific documents and a claim. Answer SUPPORT if the "
               "documents support the claim or CONTRADICT if they contradict it. The "
               "first word of your answer must be SUPPORT or CONTRADICT, followed by "
               "\" — Document [n]\" where n is the document that justifies your answer.")
CLOSED_BOOK = ("You are given a claim. Answer SUPPORT if your knowledge supports it or "
               "CONTRADICT if it contradicts it. The first word of your answer must be "
               "SUPPORT or CONTRADICT.")
INSTRUCTION_V1 = ("You are given scientific documents and a claim. Answer SUPPORT if the "
                  "documents support the claim or CONTRADICT if they contradict it, then cite "
                  "the document that justifies your answer, in the format: "
                  "SUPPORT|CONTRADICT — Document [n].")   # archived; kept for one frozen check


def gold_span(words, sets):
    # the window of whole sentences <= 100 words holding the MOST complete evidence
    # sets; ties: most compact set, then shortest window; then grown before, then after
    marks = []
    for s in sets:
        marks.append((min(s), max(s)))
    best_key = None
    best_start = None
    best_end = None
    for i in range(len(words)):
        total = 0
        for j in range(i, len(words)):
            total += words[j]
            if total > MAX_WORDS:
                break
            inside = []
            for a, b in marks:
                if a >= i and b <= j:
                    inside.append(sum(words[a:b + 1]))
            if inside:
                key = (-len(inside), min(inside), total)
                if best_key is None or key < best_key:
                    best_key = key
                    best_start = i
                    best_end = j
    if best_key is None:
        return None
    n_sets = -best_key[0]
    compact = best_key[1]
    a = best_start
    b = best_end
    total = sum(words[a:b + 1])
    while a > 0 and total + words[a - 1] <= MAX_WORDS:
        a -= 1
        total += words[a]
    while b < len(words) - 1 and total + words[b + 1] <= MAX_WORDS:
        b += 1
        total += words[b]
    return n_sets, compact, a, b + 1


def gold_window(claim, sentences):
    # D3: the gold whose best window holds the most complete sets; ties: most compact
    # set, then shortest abstract. If no set fits 100 words anywhere, widen to the most
    # compact set (claims 1110 and 1241 of the test, three more on the train)
    best_key = None
    best = None
    for doc, entries in claim["evidence"].items():
        words = [len(s.split()) for s in sentences[doc]]
        sets = []
        for e in entries:
            sets.append(sorted(e["sentences"]))
        found = gold_span(words, sets)
        if found is None:
            continue
        n_sets, compact, a, b = found
        key = (-n_sets, compact, sum(words), doc)
        if best_key is None or key < best_key:
            best_key = key
            best = (doc, a, b)
    if best:
        doc, a, b = best
        return doc, a, b, False
    widest_key = None
    widest = None
    for doc, entries in claim["evidence"].items():
        words = [len(s.split()) for s in sentences[doc]]
        for e in entries:
            a = min(e["sentences"])
            b = max(e["sentences"])
            key = (sum(words[a:b + 1]), doc, a, b)
            if widest_key is None or key < widest_key:
                widest_key = key
                widest = (doc, a, b + 1)
    doc, a, b = widest
    return doc, a, b, True


def gold_pids(claims, sentences):
    # one frozen passage id per claim for its gold window; widened = beyond 100 words
    pids = {}
    widened = []
    for qid in sorted(claims, key=int):
        doc, a, b, wide = gold_window(claims[qid], sentences)
        pids[qid] = f"{doc}:{a}-{b}"
        if wide:
            widened.append(qid)
    return pids, widened


def top3_lists(claims, run, best_pass, bge_run, bge_best):
    # the 3 best abstracts of each engine, shown by their best passage, in run order
    top3 = {}
    for qid in claims:
        top3[qid] = {}
        for engine, ranked, best in (("bm25", run, best_pass), ("bge", bge_run, bge_best)):
            picks = []
            for doc in list(ranked[qid])[:3]:
                picks.append(best[qid][doc])
            top3[qid][engine] = picks
    return top3


def grid_cells(model):
    # Phi-2 stops at k=8 like the paper; k=16 and 18 were dropped by the pre-declared
    # length rule (dense arm overflows at 16); no mid position at k=1
    ks = [1, 2, 4, 6, 8]
    if model == "llama2":
        ks += [10, 12, 14]
    cells = ["closed_book", "gold_only"]
    for arm in ("random", "bm25", "bge"):
        for k in ks:
            for pos in ("far", "mid", "near"):
                if k == 1 and pos == "mid":
                    continue
                cells.append(f"{arm}_k{k}_{pos}")
    cells.append("top3_bm25")
    cells.append("top3_bge")
    return cells


def cell_documents(cell, qid, draws, gold_pid, top3):
    # the ordered passage ids shown in one cell; the gold slot comes from the position
    # rule of the paper: far = first, mid = (n-1)//2, near = last of n = k+1 documents
    if cell == "closed_book":
        return []
    if cell == "gold_only":
        return [gold_pid[qid]]
    if cell.startswith("top3"):
        # the paper's code reverses the retrieved documents: best ranked LAST, by the claim
        return list(reversed(top3[qid][cell.split("_")[1]]))
    if cell.startswith("mixed"):
        # the paper's table 3 line: random documents BEFORE the reversed retrieved ones;
        # a random falling on a top3 abstract is replaced by the next spare of the list
        picked = top3[qid][cell.split("_")[1]]
        used = set()
        for pid in picked:
            used.add(split_id(pid)[0])
        rand = []
        for pid in draws[qid]["random"]:
            if split_id(pid)[0] in used:
                continue
            rand.append(pid)
            if len(rand) == 6:
                break
        return rand + list(reversed(picked))
    arm, k, pos = cell.split("_")
    k = int(k[1:])
    docs = draws[qid][arm][:k]
    if pos == "far":
        slot = 0
    elif pos == "mid":
        slot = k // 2                  # = (n-1)//2 with n = k+1 documents
    else:
        slot = k
    return docs[:slot] + [gold_pid[qid]] + docs[slot:]


def write_controls(claims, draws, doc_ids, sentences):
    # the two control presentations of {bm25,bge}_k4_near: same abstracts and
    # order, gold untouched, only the 4 distractors rewritten — "heads" shows each
    # by its leftmost kept window, "window" by one drawn at random in the abstract
    # (its own Random(10), never the draws generator, claims sorted by int)
    passages, windows = build_passages(doc_ids, sentences)
    index = {}
    for j, doc in enumerate(doc_ids):
        index[doc] = windows[j]
    rng = random.Random(SEED)
    controls = {"heads": {}, "window": {}}
    for qid in sorted(claims, key=int):
        heads = {}
        rand = {}
        for arm in ("bm25", "bge"):
            hs = []
            rs = []
            for pid in draws[qid][arm][:4]:
                doc = split_id(pid)[0]
                a, b = index[doc][0]
                hs.append(f"{doc}:{a}-{b}")
                a, b = rng.choice(index[doc])
                rs.append(f"{doc}:{a}-{b}")
            heads[arm] = hs
            rand[arm] = rs
        controls["heads"][qid] = heads
        controls["window"][qid] = rand
    write_once(CONTROL_FILE, controls)
    return controls


def whole_abstracts(docs, sentences):
    # e5b: the same documents shown entire, the gold too
    out = []
    for pid in docs:
        doc = split_id(pid)[0]
        out.append(f"{doc}:0-{len(sentences[doc])}")
    return out


def build_prompt(text, docs, titles, sentences, instruction=None, closed=None):
    # docs = ordered passage ids; returns (prompt, mapping n -> passage id);
    # raw prompt, no chat template, like the paper; the two optional texts exist
    # for E3 only (pathogenic instruction), the default is the frozen v3
    if not docs:
        head = CLOSED_BOOK if closed is None else closed
        return head + f"\nClaim: {text}\nAnswer:", {}
    lines = []
    mapping = {}
    for n, pid in enumerate(docs, 1):
        doc, a, b = split_id(pid)
        title = " ".join(titles[doc].split())
        body = " ".join(" ".join(sentences[doc][a:b]).split())
        lines.append(f"Document [{n}](Title: {title}) {body}")
        mapping[n] = pid
    task = INSTRUCTION if instruction is None else instruction
    prompt = task + "\nDocuments:\n" + "\n".join(lines) + f"\nClaim: {text}\nAnswer:"
    return prompt, mapping

# ---- GENERATION

def load_tokenizers():
    # the public llama tokenizer copy has no config.json: snapshot_download hands back
    # its cache folder (offline too); model_max_length silences a wrong 2048 warning
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    folder = snapshot_download("hf-internal-testing/llama-tokenizer")
    return {"phi2": AutoTokenizer.from_pretrained("microsoft/phi-2"),
            "llama2": AutoTokenizer.from_pretrained(folder, model_max_length=4096)}


def dry_run(claims, draws, gold_pid, top3, titles, sentences):
    # builds every prompt of the grid and counts with the two real tokenizers;
    # one overflow = loud stop. Writes the tightest margin of each arm to dry_run.txt
    toks = load_tokenizers()
    # llama window hard-coded for now: the real model's config is asserted at generation
    limits = {"phi2": 2048, "llama2": 4096}

    # counter check against the review's frozen number (counted under the archived v1
    # instruction): claim 636, 16 BM25 distractors, gold last -> 4059 tokens
    docs = draws["636"]["bm25"][:16] + [gold_pid["636"]]
    prompt, mapping = build_prompt(claims["636"]["text"], docs, titles, sentences)
    ref = INSTRUCTION_V1 + prompt[len(INSTRUCTION):]
    assert len(toks["llama2"](ref)["input_ids"]) == 4059

    # the gold lands where the cell says: with k=4 it is document 1, 3 or 5 of 5
    for pos, slot in (("far", 1), ("mid", 3), ("near", 5)):
        docs = cell_documents(f"random_k4_{pos}", "1140", draws, gold_pid, top3)
        prompt, mapping = build_prompt(claims["1140"]["text"], docs, titles, sentences)
        assert mapping[slot] == gold_pid["1140"]

    lines = []
    for model in ("phi2", "llama2"):
        cells = grid_cells(model) + ["mixed_bm25", "mixed_bge"]
        tight = {}
        for cell in cells:
            arm = cell.split("_")[0]
            for qid in claims:
                docs = cell_documents(cell, qid, draws, gold_pid, top3)
                shown = []
                for pid in docs:
                    shown.append(split_id(pid)[0])
                assert len(set(shown)) == len(shown), f"{model} {cell} claim {qid}: same abstract twice"
                prompt, mapping = build_prompt(claims[qid]["text"], docs, titles, sentences)
                n = len(toks[model](prompt)["input_ids"])
                margin = limits[model] - GEN_TOKENS - n
                assert margin >= 0, f"{model} {cell} claim {qid}: {n} tokens over"
                if arm not in tight or margin < tight[arm][0]:
                    tight[arm] = (margin, cell, qid, n)
        lines.append(f"{model}  (limit {limits[model] - GEN_TOKENS} = {limits[model]} - {GEN_TOKENS} ; "
                     f"{len(cells)} cells x {len(claims)} claims, no overflow; tightest margin per arm)")
        for arm in tight:
            margin, cell, qid, n = tight[arm]
            lines.append(f"  {arm:7} margin {margin:5d}  {cell:15}  claim {qid:5}  ({n} tokens)")
    with open(DRY_FILE, "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def load_model(name):
    # fp16 on the gpu; the real window size is asserted here, not the tokenizer's
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = {"phi2": "microsoft/phi-2", "llama2": "meta-llama/Llama-2-7b-chat-hf"}[name]
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16,
                                                 device_map="cuda")
    model.eval()
    window = {"phi2": 2048, "llama2": 4096}[name]
    assert model.config.max_position_embeddings == window
    return model, tok, window


def resume_keys(path):
    # a run killed mid-write can leave half a last line: drop it, keep the rest
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        lines = f.readlines()
    if lines:
        try:
            json.loads(lines[-1])
        except ValueError:
            lines = lines[:-1]
            with open(path, "w") as f:
                f.writelines(lines)
    done = set()
    for line in lines:
        done.add(json.loads(line)["claim_id"])
    return done


def generate_cell(model, tok, window, name, cell, claims, draws, gold_pid, top3,
                  titles, sentences, folder=None, override=None, instruction=None,
                  closed=None, tokens=None, decode=None):
    # bare greedy, 50 new tokens (D16); one JSONL line per claim, appended;
    # (path, claim_id) is the resume key, so a relaunch only fills the holes (D20).
    # the annex cells reuse this loop: their own folder (D20: separate paths),
    # frozen rewritten documents (override), the E3 texts and the paper's decoding
    import torch
    if folder is None:
        folder = INSTRUCTION_ID
    if tokens is None:
        tokens = GEN_TOKENS
    extra = decode or {}
    path = os.path.join(GEN_DIR, name, folder, cell + ".jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = resume_keys(path)
    start = time.time()
    new = 0
    with open(path, "a") as out:
        for qid in sorted(claims, key=int):
            if qid in done:
                continue
            if override is None:
                docs = cell_documents(cell, qid, draws, gold_pid, top3)
            else:
                docs = override[qid]
            prompt, mapping = build_prompt(claims[qid]["text"], docs, titles, sentences,
                                           instruction, closed)
            ids = tok(prompt, return_tensors="pt").to(model.device)
            assert ids["input_ids"].shape[1] + tokens <= window
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id, **extra)
            text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            row = {"claim_id": qid, "prompt_hash": hashlib.md5(prompt.encode()).hexdigest(),
                   "output": text, "mapping": mapping}
            out.write(json.dumps(row) + "\n")
            out.flush()
            new += 1
    minutes = (time.time() - start) / 60
    if new:
        print(f"{name} {cell}: {new} generations, {new / minutes:.1f} per minute", flush=True)
    else:
        print(f"{name} {cell}: nothing new (resume)", flush=True)


def pilot():
    # D14: 50 train claims, closed_book / gold_only / random_k8_near on both models,
    # plus the long random_k14_near on llama; never touches the frozen test draws
    download_data()
    doc_ids, titles, sentences = load_corpus()
    claims = load_claims("train")
    eligible = []
    for qid in claims:
        if all(doc in sentences for doc in claims[qid]["evidence"]):
            eligible.append(qid)
    rng = random.Random(SEED)          # a fresh generator, not the one behind draws.json
    chosen = {}
    for qid in sorted(rng.sample(eligible, N_PILOT), key=int):
        chosen[qid] = claims[qid]
    sisters = sister_evidence(chosen)
    passages, windows = build_passages(doc_ids, sentences)
    cum = block_scale(doc_ids, sentences)
    draws = {}
    for qid in chosen:
        banned = chosen[qid]["cited"] | sisters[qid]
        draws[qid] = {"random": draw_randoms(cum, windows, doc_ids, banned, rng)}
    write_once(PILOT_FILE, draws)
    gold_pid, widened = gold_pids(chosen, sentences)
    print(len(chosen), "pilot claims,", len(widened), "widened gold windows", flush=True)
    for name in ("phi2", "llama2"):
        cells = ["closed_book", "gold_only", "random_k8_near"]
        if name == "llama2":
            cells.append("random_k14_near")
        try:
            model, tok, window = load_model(name)
        except OSError as e:           # gated or absent repo: say it, go on (asserts still stop)
            print(name, "not available:", e, flush=True)
            continue
        for cell in cells:
            # pilots live under their own folder, never a grid path: a rerun can
            # no longer append train rows to the frozen grid files
            generate_cell(model, tok, window, name, cell, chosen, draws, gold_pid, {},
                          titles, sentences, folder=os.path.join("pilot", INSTRUCTION_ID))
        del model

def run_grid(model, prefixes):
    # the full core grid for one model, reading the frozen files; `prefixes` picks a
    # disjoint packet of cells so several machines can share the llama half, and the
    # (path, claim_id) resume makes any relaunch idempotent
    download_data()
    doc_ids, titles, sentences = load_corpus()
    queries, qrels = load_queries()
    claims = load_claims("dev")
    assert len(claims) == 188
    with open(DRAWS_FILE) as f:
        draws = json.load(f)
    with open(RUN_FILE) as f:
        run = json.load(f)
    with open(BEST_FILE) as f:
        best_pass = json.load(f)
    with open(BGE_RUN_FILE) as f:
        bge_run = json.load(f)
    with open(BGE_BEST_FILE) as f:
        bge_best = json.load(f)
    gold_pid, widened = gold_pids(claims, sentences)
    top3 = top3_lists(claims, run, best_pass, bge_run, bge_best)
    cells = grid_cells(model)
    if prefixes:
        kept = []
        for cell in cells:
            for p in prefixes:
                if cell.startswith(p):
                    kept.append(cell)
                    break
        cells = kept
    assert cells
    print(model, "grid packet:", len(cells), "cells x", len(claims), "claims", flush=True)
    loaded, tok, window = load_model(model)
    for cell in cells:
        generate_cell(loaded, tok, window, model, cell, claims, draws, gold_pid, top3,
                      titles, sentences)


def load_frozen():
    # everything a generation run reads: the corpus and the frozen files
    download_data()
    doc_ids, titles, sentences = load_corpus()
    claims = load_claims("dev")
    assert len(claims) == 188
    with open(DRAWS_FILE) as f:
        draws = json.load(f)
    with open(RUN_FILE) as f:
        run = json.load(f)
    with open(BEST_FILE) as f:
        best_pass = json.load(f)
    with open(BGE_RUN_FILE) as f:
        bge_run = json.load(f)
    with open(BGE_BEST_FILE) as f:
        bge_best = json.load(f)
    gold_pid, widened = gold_pids(claims, sentences)
    top3 = top3_lists(claims, run, best_pass, bge_run, bge_best)
    return doc_ids, titles, sentences, claims, draws, gold_pid, top3


def run_mixed(model):
    # the mixed annex cells under the core consigne — their file names are new,
    # so the (path, claim_id) resume cannot collide with the grid
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    loaded, tok, window = load_model(model)
    for cell in ("mixed_bm25", "mixed_bge"):
        generate_cell(loaded, tok, window, model, cell, claims, draws, gold_pid, top3,
                      titles, sentences)


def run_controls(model):
    # the two control presentations of {bm25,bge}_k4_near, documents read from
    # the frozen control_windows.json, gold appended last (near)
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    controls = write_controls(claims, draws, doc_ids, sentences)
    loaded, tok, window = load_model(model)
    for variant, folder in (("heads", "v3_heads"), ("window", "v3_randwin")):
        for arm in ("bm25", "bge"):
            override = {}
            for qid in claims:
                override[qid] = controls[variant][qid][arm] + [gold_pid[qid]]
            generate_cell(loaded, tok, window, model, f"{arm}_k4_near", claims, draws,
                          gold_pid, top3, titles, sentences, folder=folder,
                          override=override)


def paper_stopping(tok, device):
    # the paper's StopOnTokens (llm.py l.84-98) reproduced as-is: suffix match on
    # the token ids of its stop strings, quirks included (llama's tokenizer puts
    # BOS in front of each string, so the bare "\n" entry can never fire there —
    # that is the regime under test, to document, not to fix)
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    stops = ['\nHuman:', '\n```\n', '\nQuestion:', '<|endoftext|>', '\n']
    stop_ids = [torch.LongTensor(tok(x)["input_ids"]).to(device) for x in stops]
    class StopOnTokens(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            for s in stop_ids:
                if torch.eq(input_ids[0][-len(s):], s).all():
                    return True
            return False
    return StoppingCriteriaList([StopOnTokens()])


def run_e3(model):
    # E3: the pathogenic triptych under the paper's decoding (greedy, 15 tokens,
    # repetition penalty 1.1, their stop list), separate consigne_id "e3" (D20)
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    loaded, tok, window = load_model(model)
    noisy = "random_k8_near" if model == "phi2" else "random_k14_near"
    decode = {"repetition_penalty": 1.1,
              "stopping_criteria": paper_stopping(tok, loaded.device),
              "eos_token_id": tok.eos_token_id}
    for cell in ("closed_book", "gold_only", noisy):
        generate_cell(loaded, tok, window, model, cell, claims, draws, gold_pid, top3,
                      titles, sentences, folder="e3", instruction=E3_INSTRUCTION,
                      closed=E3_CLOSED, tokens=E3_TOKENS, decode=decode)


def run_e5b():
    # e5b on llama2, distractors = BM25 (the pre-registered budget analysis was
    # computed on the BM25 ones); whole abstracts, gold too; the frozen common
    # set of claims that fit the window is announced before anything generates
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    toks = load_tokenizers()
    fits = {}
    for arm in ("random", "bm25"):
        keep = []
        for qid in sorted(claims, key=int):
            docs = whole_abstracts(cell_documents(f"{arm}_k4_near", qid, draws,
                                                  gold_pid, top3), sentences)
            prompt, mapping = build_prompt(claims[qid]["text"], docs, titles, sentences)
            if len(toks["llama2"](prompt)["input_ids"]) + GEN_TOKENS <= 4096:
                keep.append(qid)
        fits[arm] = keep
    common = [q for q in fits["random"] if q in fits["bm25"]]
    write_once(E5B_FILE, {"random": fits["random"], "bm25": fits["bm25"],
                          "common": common})
    print("e5b common set:", len(common), "of 188 claims", flush=True)
    kept = {qid: claims[qid] for qid in common}
    loaded, tok, window = load_model("llama2")
    for arm in ("random", "bm25"):
        override = {}
        for qid in kept:
            override[qid] = whole_abstracts(cell_documents(f"{arm}_k4_near", qid, draws,
                                                           gold_pid, top3), sentences)
        generate_cell(loaded, tok, window, "llama2", f"{arm}_k4_near", kept, draws,
                      gold_pid, top3, titles, sentences, folder="v3_natural",
                      override=override)


def annex_dry_run():
    # length gate of the annex cells before any GPU, like the core dry-run but to
    # its own file; also prints the E5b fit table for both candidate retrievers
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    controls = write_controls(claims, draws, doc_ids, sentences)
    toks = load_tokenizers()
    limits = {"phi2": 2048, "llama2": 4096}
    lines = []
    for model in ("phi2", "llama2"):
        tight = None
        for variant in ("heads", "window"):
            for arm in ("bm25", "bge"):
                for qid in claims:
                    docs = controls[variant][qid][arm] + [gold_pid[qid]]
                    shown = [split_id(pid)[0] for pid in docs]
                    assert len(set(shown)) == len(shown)
                    prompt, mapping = build_prompt(claims[qid]["text"], docs, titles,
                                                   sentences)
                    n = len(toks[model](prompt)["input_ids"])
                    margin = limits[model] - GEN_TOKENS - n
                    assert margin >= 0, f"{model} {variant} {arm} claim {qid}: over"
                    if tight is None or margin < tight[0]:
                        tight = (margin, variant, arm, qid, n)
        lines.append(f"{model} controls: no overflow, tightest margin {tight[0]} "
                     f"({tight[1]} {tight[2]}_k4_near, claim {tight[3]}, {tight[4]} tokens)")
    for arm in ("random", "bm25", "bge"):
        fits = []
        for qid in claims:
            docs = whole_abstracts(cell_documents(f"{arm}_k4_near", qid, draws,
                                                  gold_pid, top3), sentences)
            prompt, mapping = build_prompt(claims[qid]["text"], docs, titles, sentences)
            n = len(toks["llama2"](prompt)["input_ids"])
            if n + GEN_TOKENS <= limits["llama2"]:
                fits.append(qid)
        lines.append(f"e5b llama2 {arm}_k4_near whole abstracts: {len(fits)}/188 fit")
    with open(ANNEX_DRY_FILE, "w") as f:
        f.write("\n".join(lines) + "\n")
    for line in lines:
        print(line)

# ---- PARSE

ECHO = r"support\s*[|/—–-]?\s*contradict"


def parse_output(text):
    # an adjacent "SUPPORT | CONTRADICT" pair is the template echoed, not an answer:
    # drop it once and parse what follows; nothing left = unclassifiable (D16)
    text = re.sub(ECHO, " ", text, count=1, flags=re.I)
    label = None
    m = re.search(r"support|contradict|refute", text, re.I)
    if m:
        if m.group(0).lower() == "support":
            label = "SUPPORT"
        else:
            label = "CONTRADICT"
    cites = []
    for c in re.finditer(r"\[(\d+)\]|document\s+(\d+)", text, re.I):
        cites.append(int(c.group(1) or c.group(2)))
    return label, cites


def pilot_report():
    # D14 thresholds: labels >= 90 %, usable citation >= 70 %. The anti-echo parser
    # reads BOTH pilots the same way: d5 = archived v1 instruction at 30 tokens,
    # v2 = the frozen instruction at 50. The gold sits LAST: its slot = len(mapping);
    # strict asks the label on the first line (hallucinated headers do not count)
    # reads the pilot folders only (the historic d5/v2/v3 pilots are frozen: on
    # disk under their old paths and in pilot_v3_backup, summarized once in
    # pilot_report.txt, which this function must never touch again)
    out = os.path.join(HERE, "pilot_report_rerun.txt")
    assert not os.path.exists(out), out + " exists: move it away first"
    lines = []
    for version in ("d5", "v2", "v3", "v3chat"):
        for name in ("phi2", "llama2"):
            for cell in ("closed_book", "gold_only", "random_k8_near", "random_k14_near"):
                path = os.path.join(GEN_DIR, name, "pilot", version, cell + ".jsonl")
                if not os.path.exists(path):
                    continue
                rows = []
                with open(path) as f:
                    for line in f:
                        rows.append(json.loads(line))
                parsed = 0
                strict = 0
                echo = 0
                unresolved = 0
                first_gold = 0
                any_gold = 0
                negated = 0
                bad = []
                for row in rows:
                    text = row["output"]
                    label, cites = parse_output(text)
                    parsed += label is not None
                    negated += bool(re.search(r"not?\s+support", text, re.I))
                    gold_slot = len(row["mapping"])
                    if gold_slot:
                        first_gold += bool(cites) and cites[0] == gold_slot
                        any_gold += gold_slot in cites
                    if re.search(ECHO, text, re.I):
                        echo += 1
                        if label is None:
                            unresolved += 1
                    head, more = parse_output(text.split("\n")[0])
                    strict += head is not None
                    if label is None and len(bad) < 3:
                        bad.append(text.replace("\n", " ")[:120])
                n = len(rows)
                lines.append(f"{version} {name} {cell}: {n} outputs; label {100 * parsed / n:.0f} % / "
                             f"first line {100 * strict / n:.0f} % (echoes {echo}, unresolved {unresolved}); "
                             f"gold cited first {first_gold}/{n}, anywhere {any_gold}/{n}; negated {negated}")
                for text in bad:
                    lines.append(f"  unparsed: {text}")
    report = "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(report)
    print(report, flush=True)

# ---- SCORE

def well_formed_label(text):
    # strict line of the Powerless table: the first word of the first NON-EMPTY
    # line must be the label (llama opens its answers with a newline, so the
    # pilot's raw first-line read fails there by construction); anti-echo first
    first = text.strip().split("\n")[0]
    first = re.sub(ECHO, " ", first, count=1, flags=re.I)
    m = re.match(r"\s*(support|contradict|refute)\b", first, re.I)
    if not m:
        return None
    if m.group(1).lower() == "support":
        return "SUPPORT"
    return "CONTRADICT"


def read_cell(name, folder, cell):
    rows = {}
    with open(os.path.join(GEN_DIR, name, folder, cell + ".jsonl")) as f:
        for line in f:
            row = json.loads(line)
            rows[row["claim_id"]] = row
    return rows


def families_of(claims):
    # claims sharing an annotated gold are one family (164 on dev); 18 of the 20
    # multi families mix the two classes, so the bootstrap resamples FAMILIES
    # inside strata of identical class composition, never single claims
    parent = {qid: qid for qid in claims}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by_gold = {}
    for qid in claims:
        for doc in claims[qid]["golds"]:
            by_gold.setdefault(doc, []).append(qid)
    for members in by_gold.values():
        for other in members[1:]:
            parent[find(other)] = find(members[0])
    families = {}
    for qid in claims:
        families.setdefault(find(qid), []).append(qid)
    out = list(families.values())
    assert len(out) == 164
    return out


def balanced(correct, labels):
    # `correct` already counts an unclassifiable output as wrong (D16)
    per = []
    for want in ("SUPPORT", "CONTRADICT"):
        hits = [correct[q] for q in correct if labels[q] == want]
        per.append(sum(hits) / len(hits))
    return sum(per) / 2


def boot_gap(correct_a, correct_b, labels, families):
    # paired cluster bootstrap of the balanced accuracy gap: families drawn with
    # replacement inside strata of equal (n SUPPORT, size) signature, so every
    # draw keeps exactly 124 SUPPORT and 64 CONTRADICT
    rng = random.Random(SEED)
    strata = {}
    for fam in families:
        sig = (sum(labels[q] == "SUPPORT" for q in fam), len(fam))
        strata.setdefault(sig, []).append(fam)
    gaps = []
    for _ in range(BOOT):
        s_a = s_b = c_a = c_b = ns = nc = 0
        for group in strata.values():
            for _ in range(len(group)):
                for q in rng.choice(group):
                    if labels[q] == "SUPPORT":
                        ns += 1
                        s_a += correct_a[q]
                        s_b += correct_b[q]
                    else:
                        nc += 1
                        c_a += correct_a[q]
                        c_b += correct_b[q]
        gaps.append((s_a / ns + c_a / nc) / 2 - (s_b / ns + c_b / nc) / 2)
    gaps.sort()
    return gaps[int(0.025 * BOOT)], gaps[int(0.975 * BOOT) - 1]


def mcnemar_p(correct_a, correct_b):
    # exact two-sided binomial on the discordant pairs
    from scipy.stats import binomtest
    flips = flops = 0
    for q in correct_a:
        if correct_a[q] and not correct_b[q]:
            flips += 1
        elif correct_b[q] and not correct_a[q]:
            flops += 1
    if flips + flops == 0:
        return flips, flops, 1.0
    return flips, flops, binomtest(min(flips, flops), flips + flops).pvalue


def holm(pairs):
    # step-down Holm over one model's contrasts; returns key -> adjusted p
    order = sorted(pairs, key=lambda x: x[1])
    out = {}
    worst = 0.0
    m = len(order)
    for i, (key, p) in enumerate(order):
        worst = max(worst, min(1.0, (m - i) * p))
        out[key] = worst
    return out


def gold_ranks(claims):
    # rank of the first annotated gold in each frozen run (1-based, 0 = beyond 101)
    with open(RUN_FILE) as f:
        run = json.load(f)
    with open(BGE_RUN_FILE) as f:
        bge_run = json.load(f)
    rank = {}
    for qid in claims:
        golds = set(claims[qid]["golds"])
        rank[qid] = {}
        for arm, r in (("bm25", run), ("bge", bge_run)):
            spot = 0
            for i, doc in enumerate(r[qid], 1):
                if doc in golds:
                    spot = i
                    break
            rank[qid][arm] = spot
    return rank


def score_report():
    # the pre-declared SCORE pass (D-stats) over every generation present: per-cell
    # table with attribution, S/C counts per arm, the closed contrasts (McNemar +
    # family bootstrap + t/Wilcoxon as sensitivity), Holm per model, the redo
    # without the suspect claims, and the per-claim csv for the scatter figure
    from scipy.stats import ttest_rel, wilcoxon
    doc_ids, titles, sentences, claims, draws, gold_pid, top3 = load_frozen()
    labels = {qid: claims[qid]["label"] for qid in claims}
    families = families_of(claims)
    rank = gold_ranks(claims)
    lines = []
    csv = ["model,folder,cell,claim_id,gold_label,pred,correct,well_formed,rank_bm25,rank_bge"]
    correct = {}
    arms = {}
    requal = {}
    for model in ("phi2", "llama2"):
        requal[model] = {"raw": {"SUPPORT": 0, "CONTRADICT": 0, None: 0},
                         "strict": {"SUPPORT": 0, "CONTRADICT": 0, None: 0}}
        lines.append(f"== {model} ==")
        for folder in ("v3", "v3_heads", "v3_randwin", "e3", "v3_natural"):
            where = os.path.join(GEN_DIR, model, folder)
            if not os.path.isdir(where):
                continue
            for fname in sorted(os.listdir(where)):
                if not fname.endswith(".jsonl"):
                    continue
                cell = fname[:-6]
                rows = read_cell(model, folder, cell)
                assert all(q in claims for q in rows)
                if folder == "v3":
                    assert len(rows) == 188, (model, cell)
                corr = {}
                wf_corr = {}
                preds = {"SUPPORT": 0, "CONTRADICT": 0, None: 0}
                wf_n = 0
                nores = 0
                first_gold = any_gold = stolen = header = 0
                mrr = 0.0
                for qid, row in rows.items():
                    label, cites = parse_output(row["output"])
                    wf = well_formed_label(row["output"])
                    preds[label] += 1
                    wf_n += wf is not None
                    if label is None and re.search(NORES, row["output"], re.I):
                        nores += 1          # a refusal, reported apart (E3's measure)
                    if folder == "v3" and not cell.startswith("mixed"):
                        requal[model]["raw"][label] += 1
                        requal[model]["strict"][wf] += 1
                    corr[qid] = int(label == labels[qid])
                    if wf is not None:
                        wf_corr[qid] = int(wf == labels[qid])
                    gold_doc = split_id(gold_pid[qid])[0]
                    mapping = {int(n): pid for n, pid in row["mapping"].items()}
                    if mapping:
                        gold_slots = [n for n, pid in mapping.items()
                                      if split_id(pid)[0] == gold_doc]
                        spots = [i for i, n in enumerate(cites, 1) if n in gold_slots]
                        first_gold += bool(cites) and cites[0] in gold_slots
                        any_gold += bool(spots)
                        if spots:
                            mrr += 1 / spots[0]
                        if cites and cites[0] not in gold_slots:
                            if cites[0] in mapping:
                                stolen += 1
                            else:
                                header += 1
                    csv.append(f"{model},{folder},{cell},{qid},{labels[qid]},{label},"
                               f"{corr[qid]},{int(wf is not None)},{rank[qid]['bm25']},{rank[qid]['bge']}")
                n = len(rows)
                correct[(model, folder, cell)] = corr
                acc = sum(corr.values()) / n
                bal = balanced(corr, labels)
                r_s = sum(corr[q] for q in corr if labels[q] == "SUPPORT")
                r_c = sum(corr[q] for q in corr if labels[q] == "CONTRADICT")
                n_s = sum(labels[q] == "SUPPORT" for q in corr)
                acc_wf = sum(wf_corr.values()) / wf_n if wf_n else 0.0
                lines.append(
                    f"{folder:10} {cell:16} n {n:3}  acc {acc:.3f}  bal {bal:.3f}  "
                    f"recS {r_s}/{n_s} recC {r_c}/{n - n_s}  none {preds[None]:2} nores {nores:2}  "
                    f"wf {wf_n:3} accwf {acc_wf:.3f}  predS {preds['SUPPORT']:3} predC {preds['CONTRADICT']:3}  "
                    f"goldcite 1st {first_gold} any {any_gold} mrr {mrr / n:.3f} stolen {stolen} header {header}")
                arm = cell.split("_")[0] if folder == "v3" else folder
                key = (model, arm)
                arms.setdefault(key, [0, 0, 0])
                arms[key][0] += preds["SUPPORT"]
                arms[key][1] += preds["CONTRADICT"]
                arms[key][2] += preds[None]
    lines.append("")
    lines.append("== predicted SUPPORT / CONTRADICT / none per arm (dev truth: 124 S / 64 C per cell) ==")
    for (model, arm), (s, c, none) in sorted(arms.items()):
        lines.append(f"{model} {arm:10} {s:5} / {c:5} / {none}")
    lines.append("")
    lines.append("== requalification of the 119 core cells (raw parse vs strict first-word-of-first-line) ==")
    for model in ("phi2", "llama2"):
        raw = requal[model]["raw"]
        strict = requal[model]["strict"]
        lines.append(f"{model}  raw S {raw['SUPPORT']} C {raw['CONTRADICT']} none {raw[None]}  "
                     f"->  strict S {strict['SUPPORT']} C {strict['CONTRADICT']} none {strict[None]}")

    for model in ("phi2", "llama2"):
        lines.append("")
        lines.append(f"== contrasts {model} (cell minus baseline, balanced accuracy) ==")
        pvals = []
        rows_out = []
        for cell, base in CONTRASTS:
            a = correct.get((model, "v3", cell))
            b = correct.get((model, "v3", base))
            if a is None or b is None:
                continue
            gap = balanced(a, labels) - balanced(b, labels)
            flips, flops, p = mcnemar_p(a, b)
            lo, hi = boot_gap(a, b, labels, families)
            qs = sorted(a)
            da = [a[q] for q in qs]
            db = [b[q] for q in qs]
            t_p = ttest_rel(da, db).pvalue if da != db else 1.0
            try:
                w_p = wilcoxon(da, db).pvalue
            except ValueError:            # all differences zero
                w_p = 1.0
            pvals.append(((cell, base), p))
            rows_out.append(((cell, base), gap, lo, hi, flips, flops, p, t_p, w_p))
        adj = holm(pvals)
        for key, gap, lo, hi, flips, flops, p, t_p, w_p in rows_out:
            cell, base = key
            lines.append(f"{cell:16} vs {base:16} dbal {gap:+.3f}  CI95 [{lo:+.3f},{hi:+.3f}]  "
                         f"discordant {flips}/{flops}  McNemar p {p:.4f}  Holm {adj[key]:.4f}  "
                         f"t {t_p:.4f}  wilcoxon {w_p:.4f}")
        lines.append(f"sensitivity without claims {','.join(SUSPECT)}:")
        for cell, base in CONTRASTS:
            a = correct.get((model, "v3", cell))
            b = correct.get((model, "v3", base))
            if a is None or b is None:
                continue
            a2 = {q: v for q, v in a.items() if q not in SUSPECT}
            b2 = {q: v for q, v in b.items() if q not in SUSPECT}
            gap = balanced(a2, labels) - balanced(b2, labels)
            flips, flops, p = mcnemar_p(a2, b2)
            lines.append(f"  {cell:16} vs {base:16} dbal {gap:+.3f}  McNemar p {p:.4f}")

    for model in ("phi2", "llama2"):
        extra = []
        for folder in ("v3_heads", "v3_randwin"):
            for arm in ("bm25", "bge"):
                cell = f"{arm}_k4_near"
                a = correct.get((model, folder, cell))
                b = correct.get((model, "v3", cell))
                if a is None or b is None:
                    continue
                gap = balanced(a, labels) - balanced(b, labels)
                flips, flops, p = mcnemar_p(a, b)
                lo, hi = boot_gap(a, b, labels, families)
                extra.append(f"{folder:10} {cell} vs grid  dbal {gap:+.3f}  "
                             f"CI95 [{lo:+.3f},{hi:+.3f}]  "
                             f"discordant {flips}/{flops}  McNemar p {p:.4f}")
        if extra:
            lines.append("")
            lines.append(f"== control cells {model} (same abstracts, other presentation) ==")
            lines.extend(extra)

    for model in ("phi2", "llama2"):
        noisy = "random_k8_near" if model == "phi2" else "random_k14_near"
        extra = []
        for cell, base in (("gold_only", "closed_book"), (noisy, "gold_only")):
            a = correct.get((model, "e3", cell))
            b = correct.get((model, "e3", base))
            if a is None or b is None:
                continue
            gap = balanced(a, labels) - balanced(b, labels)
            flips, flops, p = mcnemar_p(a, b)
            lo, hi = boot_gap(a, b, labels, families)
            extra.append(f"within e3   {cell:16} vs {base:16} dbal {gap:+.3f}  "
                         f"CI95 [{lo:+.3f},{hi:+.3f}]  "
                         f"discordant {flips}/{flops}  McNemar p {p:.4f}")
        for cell in ("closed_book", "gold_only", noisy):
            a = correct.get((model, "e3", cell))
            b = correct.get((model, "v3", cell))
            if a is None or b is None:
                continue
            gap = balanced(a, labels) - balanced(b, labels)
            flips, flops, p = mcnemar_p(a, b)
            lo, hi = boot_gap(a, b, labels, families)
            extra.append(f"e3 vs v3    {cell:16} dbal {gap:+.3f}  "
                         f"CI95 [{lo:+.3f},{hi:+.3f}]  "
                         f"discordant {flips}/{flops}  McNemar p {p:.4f}")
        if extra:
            extra.append("attribution columns have no meaning in e3: the consigne asks for no citation")
        if extra:
            lines.append("")
            lines.append(f"== e3 {model} (pathogenic consigne, the paper's decoding) ==")
            lines.extend(extra)

    extra = []
    for arm in ("random", "bm25"):
        cell = f"{arm}_k4_near"
        a = correct.get(("llama2", "v3_natural", cell))
        b = correct.get(("llama2", "v3", cell))
        if a is None or b is None:
            continue
        b2 = {q: b[q] for q in a}
        gap = balanced(a, labels) - balanced(b2, labels)
        flips, flops, p = mcnemar_p(a, b2)
        fams = []
        for fam in families:
            kept = [q for q in fam if q in a]
            if kept:
                fams.append(kept)
        lo, hi = boot_gap(a, b2, labels, fams)
        extra.append(f"v3_natural {cell} vs grid (common {len(a)})  dbal {gap:+.3f}  "
                     f"CI95 [{lo:+.3f},{hi:+.3f}]  "
                     f"discordant {flips}/{flops}  McNemar p {p:.4f}")
    if extra:
        lines.append("")
        lines.append("== e5b llama2 (same documents shown whole, common set) ==")
        lines.extend(extra)

    with open(os.path.join(HERE, "score_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "scatter_claims.csv"), "w") as f:
        f.write("\n".join(csv) + "\n")
    for line in lines:
        print(line)


def make_figures():
    # report figure: first-stage quality (rank of the first gold in the engine's
    # run, log axis, 110 = beyond the 101 kept ranks) against generation
    # correctness, near cells of the retrieval arms, llama2 row first
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    with open(os.path.join(HERE, "scatter_claims.csv")) as f:
        header = f.readline().strip().split(",")
        for line in f:
            rows.append(dict(zip(header, line.strip().split(","))))
    rng = random.Random(SEED)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
    for r, model in enumerate(("llama2", "phi2")):
        for c, arm in enumerate(("bm25", "bge", "top3", "mixed")):
            ax = axes[r][c]
            xs = []
            ys = []
            for row in rows:
                if row["model"] != model or row["folder"] != "v3":
                    continue
                cell = row["cell"]
                if arm in ("bm25", "bge"):
                    if not cell.startswith(arm + "_k") or not cell.endswith("_near"):
                        continue
                    rank = int(row["rank_" + arm])
                else:
                    if not cell.startswith(arm):
                        continue
                    rank = int(row["rank_" + cell.split("_")[1]])
                xs.append(rank if rank else 110)
                ys.append(int(row["correct"]) + rng.uniform(-0.08, 0.08))
            ax.scatter(xs, ys, s=6, alpha=0.2, edgecolors="none")
            ax.set_xscale("log")
            ax.set_xticks([1, 3, 10, 30, 100])
            ax.set_xticklabels(["1", "3", "10", "30", ">100"])
            ax.set_yticks([0, 1])
            if r == 0:
                ax.set_title(arm)
            if c == 0:
                ax.set_ylabel(model + "\ncorrect (0/1, jittered)")
    for ax in axes[1]:
        ax.set_xlabel("rank of first gold in the run")
    fig.suptitle("first-stage quality vs generation correctness (near cells, consigne v3)")
    fig.tight_layout()
    folder = os.path.join(HERE, "figures")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, "scatter_gold_rank.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


def main():
    download_data()
    doc_ids, titles, sentences = load_corpus()
    queries, qrels = load_queries()
    claims = load_claims("dev")        # the BEIR test split is the original dev
    support = 0
    multi = 0
    for c in claims.values():
        support += c["label"] == "SUPPORT"
        multi += len(c["golds"]) > 1
    assert len(claims) == 188
    assert support == 124
    assert len(claims) - support == 64
    assert multi == 10
    for qid in claims:
        assert claims[qid]["cited"] == set(qrels[qid])      # AI2 citations match the BEIR qrels
    sisters = sister_evidence(claims)

    passages, windows = build_passages(doc_ids, sentences)
    assert len(passages) == 24917
    print(len(passages), "passages")

    bm25 = build_index(passages, doc_ids, titles, sentences)
    run = {}
    best_pass = {}
    for qid in queries:
        scores = bm25.get_scores(preprocess(queries[qid]))
        order, best_score, best_window = rank_abstracts(scores, passages)
        run[qid], best_pass[qid] = run_entry(order, best_score, best_window, doc_ids)
    write_once(RUN_FILE, run)
    write_once(BEST_FILE, best_pass)
    with open(RUN_FILE) as f:
        ndcg, recall = evaluate(json.load(f))
    print(f"bm25 on passages: nDCG@10 {ndcg:.3f}  Recall@100 {recall:.3f}")
    assert round(ndcg, 3) == 0.691
    assert round(recall, 3) == 0.921

    # dense scores are not bit-reproducible across machines: computed once, then read
    if os.path.exists(BGE_RUN_FILE):
        with open(BGE_RUN_FILE) as f:
            bge_run = json.load(f)
        with open(BGE_BEST_FILE) as f:
            bge_best = json.load(f)
        print("bge run read from file")
    else:
        bge_run, bge_best = dense_run(passages, doc_ids, titles, sentences, queries)
        write_once(BGE_RUN_FILE, bge_run)
        write_once(BGE_BEST_FILE, bge_best)
    ndcg, recall = evaluate(bge_run)
    print(f"bge on passages:  nDCG@10 {ndcg:.3f}  Recall@100 {recall:.3f}")
    assert round(ndcg, 2) == 0.72
    assert round(recall, 2) == 0.96

    cum = block_scale(doc_ids, sentences)
    rng = random.Random(SEED)          # one shared generator, claims in a fixed order
    draws = {}
    for qid in sorted(claims, key=int):
        banned = claims[qid]["cited"] | sisters[qid]
        draws[qid] = {"random": draw_randoms(cum, windows, doc_ids, banned, rng),
                      "bm25": pick_distractors(run[qid], best_pass[qid],
                                               set(claims[qid]["golds"]), sisters[qid]),
                      "bge": pick_distractors(bge_run[qid], bge_best[qid],
                                              set(claims[qid]["golds"]), sisters[qid])}
    for qid in claims:
        for key in ("random", "bm25", "bge"):
            docs = []
            for pid in draws[qid][key]:
                docs.append(split_id(pid)[0])
            assert len(set(docs)) == N_DOCS
            assert not set(docs) & (set(claims[qid]["golds"]) | sisters[qid])
        rand_docs = [split_id(pid)[0] for pid in draws[qid]["random"]]
        assert not set(rand_docs) & claims[qid]["cited"]
    write_draws(DRAWS_FILE, draws)

    # frozen control: distractor n°1 of claim 1140 shows sentences 2 to 5 of abstract 41710132
    assert draws["1140"]["bm25"][0] == "41710132:2-6"

    gold_pid, widened = gold_pids(claims, sentences)
    assert widened == ["1110", "1241"]
    assert gold_pid["1110"].split(":")[1] == "13-14"
    assert gold_pid["1241"].split(":")[1] == "0-5"
    assert gold_pid["261"].split(":")[0] == "10697096"      # multi-gold: its other gold wins
    inside = 0
    for qid in claims:
        doc, a, b = split_id(gold_pid[qid])
        words = [len(s.split()) for s in sentences[doc]]
        wins = []
        for i, end, total in spans(words):
            wins.append((i, end))
        inside += (a, b) in wins
    assert inside == 187               # all but the widened window of claim 1241
    print("gold windows: 187/188 are maximal windows (1241 widened to its set);")
    print("1110 and 1241 exceed 100 words, documented exceptions")

    top3 = top3_lists(claims, run, best_pass, bge_run, bge_best)
    assert len(grid_cells("phi2")) == 46
    assert len(grid_cells("llama2")) == 73
    for line in dry_run(claims, draws, gold_pid, top3, titles, sentences):
        print(line)
    print("wrote", DRY_FILE)


if __name__ == "__main__":
    if "--grid" in sys.argv:
        where = sys.argv.index("--grid")
        run_grid(sys.argv[where + 1], sys.argv[where + 2:])
    elif "--mixed" in sys.argv:
        run_mixed(sys.argv[sys.argv.index("--mixed") + 1])
    elif "--controls" in sys.argv:
        run_controls(sys.argv[sys.argv.index("--controls") + 1])
    elif "--annex-dry" in sys.argv:
        annex_dry_run()
    elif "--e3" in sys.argv:
        run_e3(sys.argv[sys.argv.index("--e3") + 1])
    elif "--e5b" in sys.argv:
        run_e5b()
    elif "--score" in sys.argv:
        score_report()
    elif "--figures" in sys.argv:
        make_figures()
    elif "--pilot" in sys.argv:
        pilot()
    elif "--pilot-report" in sys.argv:
        pilot_report()
    else:
        main()
