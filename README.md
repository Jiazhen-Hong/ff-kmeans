# A Geometric Approach to k-means Clustering

**ff-kmeans** provides a compact Python implementation of Fission-Fusion k-means (FFkm).

**Publication:** Jiazhen Hong, Wei Qian, Yudong Chen, and Yuqian Zhang, "A Geometric Approach to k-Means Clustering," *IEEE Transactions on Knowledge and Data Engineering*, 38(3):1442-1453, March 2026.

**DOI:** [10.1109/TKDE.2025.3616858](https://doi.org/10.1109/TKDE.2025.3616858)

FFkm improves a local k-means solution by detecting two types of local model mismatch and correcting them through non-local operations:

- **one-fit-many (OFM):** one fitted center covers multiple true clusters
- **many-fit-one (MFO):** multiple fitted centers cover one true cluster

Each FFkm iteration splits one OFM cluster, merges one MFO pair, and then runs a few Lloyd updates.

<p align="center">
  <img src="figures/ffkm.png" alt="Fission-Fusion k-means" width="620">
</p>

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from sklearn.datasets import make_blobs
from ffkm import FFKMeans

X, _ = make_blobs(n_samples=1000, centers=5, random_state=0)

model = FFKMeans(
    n_clusters=5,
    random_state=0,
    ofm_method="SD",
    mfo_method="PD",
)

labels = model.fit_predict(X)

print(model.cluster_centers_)
print(model.inertia_)
print(model.history_["inertia"])
```

## Methods

The implementation supports the detection subroutines used in the paper.

OFM detection:

- `SD`: standard deviation
- `TD`: total deviation
- `RD`: epsilon-radius

MFO detection:

- `PD`: pairwise distance
- `OI`: objective increment

The six FFkm variants in the paper can be run by combining these options:

```python
FFKMeans(n_clusters=k, ofm_method="SD", mfo_method="PD")
FFKMeans(n_clusters=k, ofm_method="SD", mfo_method="OI")
FFKMeans(n_clusters=k, ofm_method="TD", mfo_method="PD")
FFKMeans(n_clusters=k, ofm_method="TD", mfo_method="OI")
FFKMeans(n_clusters=k, ofm_method="RD", mfo_method="PD")
FFKMeans(n_clusters=k, ofm_method="RD", mfo_method="OI")
```

## Usage

```python
from ffkm import FFKMeans, FissionOnlyKMeans, FusionOnlyKMeans
```

`FFKMeans` follows the main algorithm in the paper. It keeps the number of fitted clusters fixed.

`FissionOnlyKMeans` starts with fewer clusters and splits until `target_clusters` is reached.

`FusionOnlyKMeans` starts with more clusters and merges until `target_clusters` is reached.

After fitting, the model stores:

- `cluster_centers_`
- `labels_`
- `inertia_`
- `n_iter_`
- `history_`

## Example

```bash
python examples/basic_usage.py
```

## Tests

```bash
pytest
```

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@article{hong2025geometric,
  title={A Geometric Approach to k-Means Clustering},
  author={Hong, Jiazhen and Qian, Wei and Chen, Yudong and Zhang, Yuqian},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  volume={38},
  number={3},
  pages={1442--1453},
  year={2026},
  publisher={IEEE},
  doi={10.1109/TKDE.2025.3616858},
  url={https://ieeexplore.ieee.org/document/11194164}
}
```

## Notes

This repository is a compact implementation for research use. It is based on the code and paper artifacts for the TKDE version of the project. The original experiment scripts are not copied here, so this repository stays small and easy to read.
