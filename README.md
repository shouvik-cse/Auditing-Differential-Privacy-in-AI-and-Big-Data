# How Private Is Private Enough? Auditing DP Learning with Membership Inference

[![CI](https://github.com/shouvik-cse/Auditing-Differential-Privacy-in-AI-and-Big-Data/actions/workflows/ci.yml/badge.svg)](https://github.com/shouvik-cse/Auditing-Differential-Privacy-in-AI-and-Big-Data/actions/workflows/ci.yml)

An empirical study of **data privacy in AI and big data**. We train machine-learning
models with and without **differential privacy (DP-SGD)**, attack them with
**membership inference attacks** (loss, modified entropy, LiRA), and measure the
trade-off between utility, theoretical privacy (ε) and empirical leakage, including
how it changes as the dataset grows.

Everything is implemented **from scratch in NumPy**. There is no PyTorch, Opacus or TF-Privacy
dependency, and the full study (528 models) runs on a laptop CPU in about 5 minutes.

## Key findings

| | Synthetic task, non-private | DP-SGD ε=4 |
|---|---|---|
| Test accuracy | 70.1% | 60.4% |
| LiRA AUC | 0.804 | 0.555 |
| TPR @ 0.1% FPR | 5.0% (50× chance) | 0.37% |

- Weight decay improves accuracy but **does not reduce leakage**.
- At large ε, **clipping alone** gives almost all of DP-SGD's empirical protection.
- Empirical leakage of DP models is far below their theoretical ε.
- **Privacy is cheaper with big data**: at ε=4, the accuracy gap to non-private training shrinks
  from 11.3 points (n=250) to 2.9 points (n=16,000).

## Repository layout

```
privaudit/            the library
  model.py            NumPy MLP with exact, fast per-example gradient clipping
  train.py            SGD / DP-SGD (Poisson sampling, clipping, Gaussian noise)
  accountant.py       Renyi-DP accountant for the subsampled Gaussian + sigma calibration
  attacks.py          loss, modified-entropy and online-LiRA membership inference
  metrics.py          AUC, TPR@low-FPR, empirical epsilon estimate
  data.py             datasets and pool/test splits
experiments/
  tune.py             hyperparameter search on a validation split
  run_main.py         main study (3 datasets x 9 configurations x 16 models)
  run_scale.py        data-scale study
  make_figures.py     figures/  (PDF + PNG)
  make_tables.py      paper/tables.tex
tests/                unit tests (pytest)
results/              CSV outputs (raw per-model and aggregated)
paper/                IEEE LaTeX paper: main.tex, refs.bib (30 refs), tables.tex, figures/
```

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh
```

Then upload `paper/` to Overleaf (it has `IEEEtran`) and compile `main.tex`.
A pre-built PDF of the paper is in `paper/paper.pdf`.

## Tests

```bash
pip install pytest
pytest -v
```

GitHub Actions runs the tests on Python 3.10-3.12 on every push. Click **Run workflow** on the Actions tab
to also reproduce the full study and download the results.

## Correctness checks

- Per-example clipped gradients match brute-force computation to 1e-13; gradients match finite differences.
- The accountant gives ε = 3.01 for the MNIST setting of Abadi et al. (σ=1.1, q=256/60000, 60 epochs, δ=1e-5), which matches published values.
- The empirical-ε estimator returns 0 on random scores and never exceeds the theoretical ε for DP models.

## Citation

```bibtex
@misc{partho2026dpaudit,
  author = {Partho, Anindya Jayder},
  title  = {How Private Is Private Enough? Auditing Differentially Private Learning
            with Membership Inference for AI and Big Data},
  year   = {2026},
  note   = {National Institute of Technology Rourkela}
}
```

## Author

Anindya Jayder Partho, Department of Computer Science and Engineering, NIT Rourkela.

## License

MIT. See [LICENSE](LICENSE).
