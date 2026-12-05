# Offline Policy Learning under Action-Disclosure Privacy

Official implementation of **Action-Disclosure Private Learning (ADPL)** for the AAAI 2027 paper *Offline Policy Learning under Action-Disclosure Privacy*.

ADPL estimates two causal coordinates using doubly robust scores and selects a welfare-maximizing policy from four canonical mechanisms under a given action-disclosure privacy budget.

## Installation

From the repository root, create a virtual environment with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the results

The following commands run ADPL on three datasets. Each experiment uses 100 repetitions with 10,000 observations per repetition.

**Synthetic S1**

```bash
python dgp1.py --output_dir dataset/S1
python run_main_experiment.py --dataset S1 --repetitions 100 \
  --epsilons 0.5,1,2,4,inf --output-dir results/S1
```

**Synthetic S2**

```bash
python dgp2.py --output_dir dataset/S2
python run_main_experiment.py --dataset S2 --repetitions 100 \
  --epsilons 0.5,1,2,4,inf --output-dir results/S2
```

**Semi-synthetic (Bank Marketing)**

```bash
python run_semi.py --output-dir results/bank
```

The real covariates and loan status come from the source records, while actions and outcomes are simulated. The [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306) is downloaded on demand. An existing data file can be specified with `--data-csv`.


## Citation

```bibtex
@inproceedings{zhang2027actiondisclosure,
  title     = {Offline Policy Learning under Action-Disclosure Privacy},
  author    = {Zhang, Renye and He, Huimei and Chen, Feng and Hou, Chen
               and Gao, Yijie and Ye, Guo and Huang, Yiyan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
