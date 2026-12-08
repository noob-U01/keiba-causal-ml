# Third-Party Notices

This repository contains original MIT-licensed research code and relies exclusively on permissive open-source libraries. Neither proprietary racing data nor trained model weights are distributed.

| Dependency | License | Role in Pipeline |
|---|---|---|
| [TabICLv2](https://github.com/soda-inria/tabicl) | BSD-3-Clause | Stage B tabular foundation model (tabular in-context learning) |
| [AutoGluon Tabular / Amazon Mitra-v2](https://github.com/autogluon/autogluon) | Apache-2.0 | Stage B tabular foundation model (`MITRA`) |
| [LightGBM](https://github.com/microsoft/LightGBM) | MIT | Stage A tree ensemble & Stage B baseline comparator |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | Stage A past-run sequence & symmetric PairClash Set-Transformer |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause | Preprocessing & auxiliary metrics |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | Numerical array operations |
| [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause | Constrained simplex optimization & calibration |
| [pandas](https://github.com/pandas-dev/pandas) | BSD-3-Clause | Time-indexed tabular processing |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | PSF-based | Static evaluation figure generation |

## Data Source Notice

Evaluation metrics reported in `README.md` were measured locally against user-subscribed JRA-VAN Data Lab. (`JV-Link`) records in compliance with JRA-VAN Terms of Service. Raw race records, official odds/payouts, horse/jockey identifiers, and weights trained on JRA-VAN data are intentionally excluded from this repository.
