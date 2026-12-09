# Reproducing the paper's experiments

Code and data for *Budget-Constrained Q-RAG: QUBO-Based Diverse Evidence Selection with Simulated Annealing for Retrieval-Augmented Generation* (IEEE Access submission).

Every experiment calls the selector in `../server/qubo.py` unchanged. All randomness is seeded, so the same commands give the same numbers.

## Environment

Python 3.12 with:

```
pip install numpy scikit-learn dwave-neal fastembed pyarrow
```

`fastembed` and `pyarrow` are only needed for the HotpotQA experiment.

Run every command from this `paper/` folder. `../server` is the folder that holds `qubo.py`.

## Experiments

| Paper section | Command | Output |
|---|---|---|
| Solver vs exhaustive search, anytime behaviour, scaling | `python experiments.py ../server results/exp.json exact` (likewise `anytime`, `scaling`) | `results/exp.json` |
| Controlled pools, wide / narrow family (60 pools each, seeds 1000+k) | `python experiments.py ../server results/exp.json rag` and `rag_narrow` | `results/exp.json` |
| Ablations (24 narrow pools, seeds 5000+k) | `python experiments.py ../server results/exp.json ablation 24` | `results/exp.json` |
| Matched-count and matched-budget baselines, exact knapsack, repair statistics, metric thresholds | `python experiments_baselines.py ../server results/baselines.json 60` then `python summarise_baselines.py results/baselines.json` | `results/baselines.json` |
| Relevance scorer: grouped cross-validation, AUC vs cosine similarity | `python rf_scorer_check.py data/rf_training_data.csv results/rf_scorer_check.json` | `results/rf_scorer_check.json` |
| HotpotQA distractor dev set (1,000 questions, seed 0) | see below | `results/hotpotqa_1000.json` |

### HotpotQA

Download the distractor validation split, `distractor/validation-00000-of-00001.parquet`, from the Hugging Face dataset `hotpotqa/hotpot_qa`. Then run:

```
python experiments_hotpotqa.py embed ../server <parquet> hotpot1000.npz 1000 0
python experiments_hotpotqa.py run   ../server hotpot1000.npz results/hotpotqa_1000.json
python summarise_hotpotqa.py results/hotpotqa_1000.json
```

The first command embeds every paragraph with BAAI/bge-small-en-v1.5 (the deployed encoder) and counts tokens with its tokenizer. The second runs every selector on each question's 10-paragraph pool, under the paper's default QUBO weights. Nothing is tuned on HotpotQA.

## Data

- `data/rf_training_data.csv`: the Random Forest's training set. 1,500 (question, passage) pairs: 150 questions generated over 25 documents, 10 retrieved candidates each, 24.5% labelled useful. Questions and labels were produced by an LLM (Gemini), as described in the paper. Columns: `query`, `chunk_id` (`<document hash>_<chunk index>`), `label`, and the 12 descriptors. The source documents themselves are not included.
- The synthetic candidate pools are not stored; `experiments_pool.py` regenerates them from their seeds.

## Seeds

| What | Seed |
|---|---|
| Annealer | seed 7, 120 reads × 1,200 sweeps |
| Controlled pools | `default_rng(1000 + k)`, k = 0…59 |
| Ablation pools | `default_rng(5000 + k)` |
| Solver-verification problems | `default_rng(100 + n)` |
| Random Forest | `random_state=42` |
| Grouped CV | `GroupKFold(5)` |
| HotpotQA question sample | `default_rng(0)` |
