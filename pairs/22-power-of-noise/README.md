# 22 — The Power of Noise (Cuconasu et al., SIGIR 2024)

Pair: Julie Dornat & Moustapha. Does random noise in a RAG prompt really help generation?
We reproduce the paper's reader experiments on NQ-open (Llama-2-7b-chat, 4-bit, a
500-question sample), then re-ask its three questions on SciFact claim verification
with the format artefacts removed (188 labelled claims, Phi-2 and Llama-2-7b-chat,
26,122 frozen generations).

## Run

```
pip install -r requirements.txt
python p2/method.py             # rebuilds + verifies the frozen pipeline, byte-identical or it stops (CPU; needs the testbed's data/scifact in place)
python p2/method.py --score     # re-parses the 26,122 generations -> p2/score_report.txt
python p2/method.py --figures   # rebuilds p2/figures/ from p2/scatter_claims.csv
jupyter notebook reproduce.ipynb  # the NQ reproduction (CUDA GPU tested on an RTX 5060,  Llama-2 licence accepted, HF_TOKEN in .env, ~3.2 GB downloaded from the authors' Drive & GitHub repository)
```

## Numbers

Retrieval (our passage index, 24,917 windows of <= 100 words): BM25 nDCG@10 0.691
(bank 0.676, p = 0.07) ; BGE-small 0.723 (bank 0.710). No testbed row and no
results.json: generation paper, per the bank's rule — our numbers live here.

Reproduction (NQ-open, Llama-2-7b-chat 4-bit, 500 questions per split and
15-token cap as in the paper): 30 experiments, the 20 of the paper's Tables 1-3 (plus a
closed-book run on the test split) and 10 `_noans` variants where the random passages never
contain the answer (the paper's definition; the authors' code does not filter them).
Accuracy %, ours (paper): closed book 10.6 (11.2) ; gold only 57.0 (56.4) ;
gold + 4 random 51.0 (52.2) ; gold + 4 distractors 36.8 (38.0).
Our accuracy is within 4.1 points of the paper's in all 29 experiments that have a paper value.
18 of the paper's 19 values fall inside our 95% CIs (27 of 29 counting the `_noans`
variants); the exception (BM25 ret4 + rand10, 24.2 vs 28.3, -4.1 pp) is examined in the
notebook. We are below the paper in 26 of 29; part of this offset (1.7 pp for the exception) is
already there without random passages, `_noans` changes accuracy by at most 0.6 pp, and
the cause is not identified.
Claims of the paper (29 paired comparisons, Holm per family): 17 supported, 11 inconclusive,
1 contradicted, same verdicts with `_noans`. Reproduced: documents beat no document
(gold only +46.4 pp), distracting passages hurt more than random ones, random passages help
with 4 retrieved passages (+4.4 to +6.8 pp). Extras: `NO-RES` rates, answer
present/absent split, 15-token cap ablation (100 questions).

SciFact transfer (balanced accuracy, 188 claims, pre-declared contrasts):
- the evidence helps: closed-book 0.619 -> gold-only 0.765 (Phi-2; McNemar
  p = 0.0005, Holm 0.0032) ; Llama-2 0.500 -> 0.570
- no significant gain from noise anywhere: 0/46 noisy cells above gold-only on
  Phi-2 (on Llama-2, 7/73 edge above by <= 0.031 and 4 more tie; none is a tested
  contrast, none survives a test); at k = 14 (Llama-2) the CI [-0.113, +0.001]
  excludes a gain of the paper's size (+0.022)
- under the paper's own instruction (E3) the noisy cell collapses to 0.092
  (Phi-2; 159/188 unparseable outputs)
- positions replicate on Phi-2: mid is the worst slot in 11/12 (arm, k) triples
  (mid vs near, Holm 0.022); near vs far is ns

## Deviations from the submitted protocol

- Precision. The SciFact readers ran in float16, while the public `Protocols.md`
  announced 4-bit quantization: the frozen design record set float16 unless GPU
  memory forced quantization, and the 24 GB school GPUs did not. Reported in the
  report (Limitations and the "Declared deviations" appendix).
- Random pool. The random-noise pool excludes each claim's cited abstracts but
  not, as the protocol sheet announced, the query's top-100 retrieved passages.
- Timing. Twelve timing generations on test prompts were run on 2026-11-23 to
  time Phi-2; their outputs were never read for scores.

## Files

`p2/` (one-file method, frozen runs and draws, the 26,122 raw generations,
`score_report.txt`, `scatter_claims.csv`, `figures/`) ; `reproduce.ipynb` (the NQ
reproduction) ; `demo.md` (the three demo queries + fallback recording) ;
`slides.pdf` (the slides of the talk) ;
`additional-documents/Protocols.md` (the protocol as submitted).
