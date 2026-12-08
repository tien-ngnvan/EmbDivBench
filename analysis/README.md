# Production FAQ Gap Discovery + Diversity-aware Curation

`prod_gap_diversity_analysis.ipynb` analyzes the production FAQ export
(`documents/data/prod_conversation_real_user/`, 2,982 requests to the KA
`knowledge-assistant-crystal`, snapshot 2026-11-18) with the EmbDivBench
diversity toolkit:

- **UC1 – Production Query Gap Discovery**: every unique production query is
  cosine-matched against the local evaluation baselines (KA-73 + SA-24) and
  classified as `already_covered` / `semantically_similar` / `new_scenario`
  (+ `smalltalk_bucket` / `unclear` buckets), with production evidence signals
  (refusal, zero-citation, human-support, eval-vs-prod conflict) attached.
- **UC2 – Diversity-aware Evaluation Dataset Curation**: near-duplicate
  grouping, frequency-weighted medoid representatives, FPS selection
  (EmbDivBench `fps_order`), diversity before/after with the paper-recommended
  measures + Variety/Balance/Disparity, and a candidate list that is
  **pending human review** — nothing is auto-promoted.

## How to run

```bash
pip install jupyterlab ipykernel   # once, if no kernel exists
jupyter lab                        # open analysis/prod_gap_diversity_analysis.ipynb
```

Then **Run All**. The notebook is self-bootstrapping and GPU-aware: with
`nvidia-smi` present it installs/keeps the CUDA torch build (encoder prints
`torch device: cuda`), otherwise the CPU wheel (~200MB). It also installs
`sentence-transformers`, `vendi-score` and downloads the embedding models
(MiniLM ~90MB; mpnet ~420MB when `RUN_MODEL_SENSITIVITY=True`).
Verified on Python 3.14 (torch 2.15.0+cpu) and on Colab GPU runtimes.

If a GPU exists but torch reports CPU, C2 prints a warning with the fix:
`pip install -U torch --index-url https://download.pytorch.org/whl/cu121`.

### Smoke vs full run

| Mode | `CFG["CASE_LIMIT"]` | Use |
|---|---|---|
| Smoke (default) | `20` | Fast CPU verification of the whole pipeline (~6s after first install) |
| **Full** | `None` | Real analysis of all 2,812 unique queries — run on GPU (e.g. Google Colab) |

Smoke-mode numbers are pipeline-verification values, **not statistics** — do
not report them.

### If torch has no wheel for your Python

```bash
conda create -n embdiv python=3.12 -y
conda run -n embdiv pip install torch --index-url https://download.pytorch.org/whl/cpu \
    sentence-transformers vendi-score jupyterlab ipykernel
python -m ipykernel install --user --name embdiv   # pick the "embdiv" kernel
```

## Key configuration (`CFG`, cell C1)

- `SIM_COVERED = 0.45` / `SIM_SIMILAR_MIN = 0.30` — calibrated on KA-73
  internal variants: weakest true PARAPHRASE scores 0.452, weakest true
  SYNONYM 0.290, while true TYPO variants score 0.053–0.261 (embedding
  similarity is blind to typos — documented blind spot). Raw similarities are
  always kept in the outputs; thresholds only derive `status`.
- `NEARDUP_SIM = 0.90` — near-duplicate grouping.
- `FPS_TOP_N = 50` — size of the proposed supplement.
- `RE_EMBD = False` — reuse the saved embedding matrix (`out/.cache/embeddings/emb_matrix_<model>_<ids-hash>.npz`)
  when the model + query/case ids match the current run, skipping the encode pass entirely
  (full-run encode is the single slowest step); set `True` to force a fresh encode. The
  filename is content-addressed, so smoke runs (`CASE_LIMIT=20`) and input refreshes get
  their own file and never clobber the full-run matrix.
- `MEASURES` — the paper's recommended set (graph_entropy, chamfer_dist,
  sum_bottleneck, mst_dispersion, vendi_score, mean_pw_dist).

## Outputs (`analysis/out/`)

| File | Content |
|---|---|
| `prod_queries_enriched_v1.csv` / `.jsonl` | one row per analyzed unique query (JSONL follows the task.md §5 schema) |
| `evaluation_candidates_v1.jsonl` | UC2 candidates: `proposed` / `pending_review` / `duplicate_variant` |
| `cluster_coverage_v1.csv` | per-cluster coverage table |
| `diversity_metrics_v1.csv` | pool vs selected vs KA-73 × measures + V/B/D |
| `gap_report_2026-11-18.md` | UC1 report (methodology, thresholds, conflicts, limitations) |
| `evaluation_coverage_report_v1.md` | KPI skeleton (task.md §6) + artifact hashes |
| `model_sensitivity_v1.csv` | MiniLM vs mpnet stability (when sensitivity enabled) |
| `figures/` | `paper_figure_2_spearman.png` + `paper_figure_4_incremental_construction.png` + `paper_figure_5_embedding_dimensions.png` (rendered from the paper PDF), `diversity_measures_heatmap.png` (all 20 registered measures × sets, family-grouped + V/B/D panel), `pca_status_scatter.png` (V/B/D view by status), `pca_flip_after_supplement.png` (V3 — simulated supplement effect: same PCA view with the 97 baseline cases as red squares + the FPS-50 circled) |
| `.cache/` | embedding caches (per-text xxhash, idempotent reruns) + `emb_matrix_*.npz` (saved embedding matrices, RE_EMBD reuse) |

All text written to disk is PII-masked (emails → `<email>`). Every artifact
gets a 12-hex SHA-256 content hash printed at the end of C13.

## Rules of engagement

- Inputs (`KA-baseline_v1.json`, `SA-validation_v1.json`, the CSV) are
  READ-ONLY; `cases_hash` integrity is asserted in the notebook.
- Production queries are not an evaluation dataset. Candidates require human
  review (expected behavior, criticality) and must be versioned separately
  from the fixed KA-73 benchmark.
- EmbDivBench is used via `sys.path` (no editable install — its pyproject
  pins older pandas/numpy and would downgrade the environment).
