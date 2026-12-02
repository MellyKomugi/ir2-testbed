# Demo queries (SciFact claim verification: the BM25 first stage vs the paper's method)

Open `pairs/22-power-of-noise/demo/demo.html` in a browser: no server, no network, no GPU
(`demo_standalone.html` is the same page in one file). One screen, three tabs: `→` goes from the
hero to the failure to the wildcard, `L` shows the second reader, and `demo.html#selftest`
checks the page before a talk.

The paper changes no ranking (nDCG@10 and Recall@100 are unchanged by construction): it changes
what enters the reader. So the screen shows one claim in two contexts side by side, each with
its documents in prompt order, the labelled evidence marked, the reader's answer and its score
over the 188 test claims. Left, the baseline: the BM25 first stage, top-3 passages handed to the
reader as retrieved (BM25 over 100-word passages, nDCG@10 0.691; the testbed's own run over
abstracts, 0.676). Right, the paper's method: the very same three passages, after 6 random
documents. Nothing else differs. The reader shown is Phi-2; Llama-2-chat is one key away.
Everything is precomputed: 4,512 frozen generations (188 claims × 12 contexts × 2 readers),
every prompt rebuilt and md5-checked against the stored run (`demo/build_report.txt`).

- **Hero** (claim 1140): "Taking 400mg of α-tocopheryl acetate helps to prevent prostate
  cancer." Truth: CONTRADICT. The method clearly wins: with the baseline's top-3 Phi-2 answers
  SUPPORT, with six random documents in front of the same three passages it answers CONTRADICT.
  Why, and it is not a reading: BM25 ranks the evidence abstract first but retrieves its
  introduction ("A large-scale randomized trial suggested that vitamin E may reduce risk of
  prostate cancer…"), so the evidence is in neither context. And with nine documents Phi-2 no
  longer cites: here, as for 185 of the 188 claims, it writes the label and goes on with a tenth
  "Document [10]" of its own; with three documents it cites one of them for 185 claims. The
  random documents moved the answer; they did not bring the evidence. Llama-2 answers SUPPORT on
  both sides.
- **Failure** (claim 53): "ALDH1 expression is associated with poorer prognosis in breast
  cancer." Truth: SUPPORT. The method clearly loses: with the baseline's top-3, evidence ranked
  first, Phi-2 answers SUPPORT and cites it; with six random documents in front of the same
  three passages it answers CONTRADICT, again without citing any of them. Why, explained
  with the opposite claim 51 ("…better breast cancer outcomes", same evidence, truth
  CONTRADICT): on each side Phi-2 gives both claims the same answer, SUPPORT to both with the
  baseline, CONTRADICT to both with the method. The random documents shift the answer, they do
  not make the reader read. Over the 188 claims they fix 7 of Phi-2's answers and break 14
  (0.663 with the baseline, 0.642 with the method; no test was declared on this pair of
  contexts). Llama-2 answers SUPPORT to both claims on both sides.
- **Wildcard**: taken from the room among the 188 labelled test claims (search by words or by
  number, a list of topics, or a random draw). A verdict needs a ground truth, so a free-text
  claim cannot be scored, and nothing is generated live. Backup, and the claim of the recording:
  claim 130, "Articles published in open access format are more likely to be cited than
  traditional journals." (truth SUPPORT): wrong on both sides, with the same answer as its
  opposite claim 129.

Demo claims were chosen from the test claims after the runs, for presentation only: nothing was
tuned on them.

Fallback recording (2 minutes): recorded on Wednesday evening, link to follow here.
