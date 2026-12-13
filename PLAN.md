# Plan: visual tokens for the vidflash drafter, evaluated against DREAM

Target model: LLaVA-1.6-Vicuna-7B. Benchmarks and metrics: the six DREAM benchmarks
(ScienceQA, ChartQA, MathVista, OCRBench, MMT-Bench, SEED-Bench-2), 50 samples each,
greedy, 256 new tokens, reported as speedup and τ (tokens per step), as in DREAM's
Table 1. DREAM has already been run on the same prompts with
`dream/evaluation/eval_metrics.py`; vidflash runs through `eval_metrics.py`, which
shares its sampling, prompts, AR baseline and metric code.

Drafters: [`vidflash-text-K8`](https://huggingface.co/ricardotk002/vidflash-text-K8)
and [`vidflash-vision-K8`](https://huggingface.co/ricardotk002/vidflash-vision-K8)
(4 layers, hidden 1024, block 8, target layers 1/8/15/22/29).

## Status

- [x] Phase 0 code: `eval_metrics.py`, `setup_env.sbatch`, `smoke_test.sbatch`, `run_all.sbatch`
- [ ] Phase 0 runs: smoke test (match ≈ 100%), then `run_all`, then the table against DREAM
- [ ] Phase 1a: alignment diagnostics and offline τ on a dev split
  (code: `diagnose.py`, `diagnose.sbatch`; its offline drafts match `model.Drafter`'s logits to 2e-6)
- [ ] Phase 1: visual tokens into the released drafters, no training
- [ ] Phase 2: visual token compression, no training
- [ ] Phase 3: train the visual path, rerun Phases 1–2
- [ ] Phase 4 (optional): T = 1, entropy-selected target layer

## How each drafter sees the image

**DREAM** ([arXiv:2505.19201](https://arxiv.org/abs/2505.19201)): the drafter's input
sequence is the target's input embeddings (text plus the projector's visual tokens,
subsampled to a fraction r). Its cross-attention takes queries from the drafter and
keys/values from the target's last-layer features of every prompt token. Visual token
compression (§3.3) prunes only the drafter's visual input, ranked by the attention each
token receives in the target's last layer; the keys/values stay complete.

**vidflash** (FlashMap, a flow-map version of DFlash,
[arXiv:2602.06036](https://arxiv.org/abs/2602.06036)): the queries are only the K block
slots. The prompt reaches the drafter only as key/value entries in every layer:
`fc → hidden_norm` of the target's hidden states at 5 layers, plus one anchor entry,
`anchor_proj → anchor_norm` of the last accepted token's word embedding. DFlash finds
key/value injection beats input fusion (Table 9: τ 4.2 vs 3.5 on GSM8K).

- `vidflash-text-K8` hides image positions; it still gets visual information through
  the text positions after the image, which have attended to it inside the target.
- `vidflash-vision-K8` also reads the hidden states at image positions: the same
  keys/values DREAM has at visual positions.

**Key fact:** LLaVA's projector outputs live in the 4096-d word-embedding space, which is
exactly what `anchor_proj` (4096 → 1024) was trained on. So raw image tokens can enter
either drafter as extra key/value entries without new weights: this is DREAM's
"visual tokens as drafter input", in vidflash form. The "vision encoder" is LLaVA's own
CLIP + projector output, already computed during the prefill.

## Related work

| Paper | Visual input to the drafter | Finding relevant here |
|---|---|---|
| [DREAM](https://arxiv.org/abs/2505.19201) | input embeddings incl. visual tokens; target features as keys/values | LLaVA-1.6-7B, T=0: 2.23× / τ 5.51 average; keeping 75% of visual tokens is the best trade-off |
| [MMFlash](https://arxiv.org/abs/2611.18482) | none (target states only) | acceptance on the most image-dependent tokens 22% vs 46% on the least, even after multimodal training; upweights image-dependent tokens in the loss |
| [GLANCE](https://arxiv.org/abs/2609.00355) | target fused states only (block drafter initialised from DFlash) | zeroing the states drops τ to 1.11; ViSpec-style visual tokens add at most 0.08 τ on top of fused states; raw visual tokens on top of fused states not tested |
| [HiViS](https://arxiv.org/abs/2509.23928) | none; visual information mixed into text embeddings | modality gap: LLaVA's visual hidden states have far larger magnitude and variance than text, especially early layers; τ 3.28 (visual-injected text) vs 3.04 (visual + text tokens) vs 2.16 (text only) on ChartQA |
| [ViSpec](https://arxiv.org/abs/2509.15235) | learnable-query compressor + one global image vector | τ flat from 1 to 64 compressed tokens; many redundant image tokens dilute a small drafter's attention |
| [VisHead-Spec](https://arxiv.org/abs/2611.21839) | deep-layer image rows routed to a few drafter heads | blocking image attention cuts draft time 40.8% at batch 64 |
| [Survey](https://arxiv.org/abs/2608.20743) | taxonomy of all of the above | failures concentrate on OCR and localised visual evidence; recommends light, compressed, uncertainty-gated vision conditioning |

Gap this project fills: raw visual tokens on top of a block drafter that already reads
fused target states, and any of this on LLaVA-1.6 with DREAM's benchmarks.

## Aligning image embeddings with the drafter's text space

Pushing projector outputs through `anchor_proj` creates four mismatches:

1. **Geometry:** image embeddings differ from word embeddings in norm, mean and
   covariance (HiViS). `anchor_norm` fixes overall scale only.
2. **Meaning:** `anchor_proj` has only seen word embeddings; at the input layer an image
   embedding's nearest words are mostly noise. Meaning appears in the target's middle layers.
3. **Role:** the drafter has only ever seen one entry on this path, the token right
   before the block. Thousands of such entries can be mistaken for it, hurting slot 1.
4. **Attention budget:** about 2,000 image entries against about 50 text entries and one
   anchor can pull attention away from the anchor (ViSpec's dilution argument).

Training-free mappings, calibrated on images from DREAM's training split (never eval images):

| Name | Mapping before `anchor_proj` |
|---|---|
| M0 raw | none |
| M1 norm | rescale to the typical word-embedding norm (weighted by anchor-token frequency) |
| M2 moments | whiten image embeddings, re-colour to word-embedding mean and covariance (shrinkage, top-256 PCA) |
| M3 verbalise | decode the target's hidden state at each image position (layer 15 or 22) through its LM head, use the resulting mixture of word embeddings (top-k); entropy gives a free compression score and duplicates can be merged; about 1–2% of prefill cost |

Applied with every mapping: an attention penalty on image entries that scales with
their count (with a matching boost when tokens are merged), original positions kept.
For vision-K8's feature path: rescale the shallow-layer parts at image positions, or
keep deep layers only (VisHead-Spec).

## Phase 0: evaluation setup

`eval_metrics.py` settings: drafter × flow-map steps × prompt positions the drafter
reads (`trained`, `visible`, `hidden`). `run_all.sbatch` runs text-K8 as trained,
text-K8 with image positions visible, and vision-K8 as trained.

```
sbatch --account=<account> setup_env.sbatch   # once
sbatch --account=<account> smoke_test.sbatch  # 2 samples per benchmark
sbatch --account=<account> run_all.sbatch     # 50 samples per benchmark
```

Then merge the vidflash and DREAM `summary.json` files into one table.

## Phase 1a: diagnostics before timed runs

Dev split: items from DREAM's training split of each benchmark (disjoint from eval).

- Geometry of image vs word embeddings before and after each mapping: norm ratio,
  mean cosine, CKA, nearest words, verbalised words.
- Drafter attention mass on anchor vs text vs image entries per layer; slot-1 accuracy
  (role confusion).
- Offline τ (teacher-forced, no timing, as in `train.py`'s validation), split into
  quartiles of MMFlash's image dependence
  d = KL(p(·|prefix, image) ‖ p(·|prefix)), which needs one extra target pass without the image.

Mappings and settings are chosen on the dev split; only winners go to the timed runs.

## Phase 1: visual tokens, no training

| Arm | text-K8 | vision-K8 |
|---|---|---|
| I0 as trained | text-position features only | + features at image positions |
| I1 features visible | + features at image positions | = I0 |
| I2 add embeddings | + mapped projector embeddings as key/value entries | features + embeddings |
| I3 replace | — | embeddings instead of image-position features |

## Phase 2: compression, no training

- Keep ratios r ∈ {1.0, 0.75, 0.5, 0.25} as in DREAM, plus 0.
- Scorer: DREAM's attention received in the target's last layer, computed inside the timed region.
- Targets: C-emb (injected embeddings only; the faithful DREAM analogue),
  C-feat (image-position features), C-both.
- Dropped entries are removed from the drafter's KV buffer (original positions kept),
  so draft time really falls.
- Ablation at r = 0.25 on two benchmarks: random, uniform stride, 2×2 pooling, last-token attention.

At batch size 1 the drafter's cost is small (DFlash Fig. 3), so expect compression to
change τ more than speed.

## Phase 3: train the visual path (drafter frozen)

- **Adapter:** residual adapter initialised at the best training-free mapping, its own
  copy of `anchor_proj`/`anchor_norm`, an image-type embedding, zero-initialised per-layer
  gates and a learned attention penalty, so step 0 equals the no-training result.
- **Resampler variant:** 1, 4 or 16 learned queries (ViSpec); optional global image
  vector added to the block inputs.
- **Loss:** DFlash block loss with MMFlash's image-dependence weighting, plus a small
  alignment loss toward the verbalised embeddings (λ ≈ 0.1–0.2).
- **Training:** random keep ratio per batch; optional ablation unfreezing the
  cross-attention K/V projections.
- **Data:** DREAM's recipe (55k mix665k + 1k train items per benchmark, via DREAM's
  split scripts so eval stays held out), responses regenerated by LLaVA with `data.py`;
  plus a COCO-only run (current `data/train.jsonl`) to separate data from adapter.
- Train on both drafters, then rerun Phases 1–2.

## Hypotheses

1. vision-K8 beats text-K8 modestly overall, most on OCRBench and ChartQA.
2. Raw embeddings without alignment (M0) hurt or do nothing; aligned ones help text-K8 a
   little and vision-K8 barely (GLANCE: ≤ 0.08 τ).
3. Gains concentrate on image-dependent tokens (MMFlash quartiles).
4. Compressing injected embeddings costs little τ (ViSpec); compressing image-position
   features costs more. Without training, compression may even help by reducing dilution.

## Final table

Same layout as DREAM Table 1: rows are DREAM (as released and per keep ratio), each
vidflash arm × r, each trained adapter × r; columns are the six benchmarks and the
average, each with speedup and τ. Each speedup is against its own AR baseline, so
absolute tokens/s are reported too.
