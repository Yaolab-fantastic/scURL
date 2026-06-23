# scURL

**scURL: Uncertainty-Sharpened Representation Learning for Single-cell Multi-omics Clustering**


## Requirements

Recommended environment:

* Python 3.8+
* PyTorch
* scanpy
* numpy, pandas, scipy
* scikit-learn
* h5py
* timm
* umap-learn
* tqdm



## Example Notebook

An example notebook is provided:

```text
notebooks/scURL_GSM.ipynb
```

The notebook demonstrates how to run scURL on example single-cell multi-omics data and save the clustering outputs.

## Repository Structure

```text
scURL/
├── data/          # input data
├── notebooks/     # notebook
├── outputs/       # Output directory
├── pretrained/    # Pretrained weights
└── scURL/         # Source code
```

## Citation

The manuscript is currently under review. Please cite the repository or use the following provisional citation:

```bibtex
@article{liu2026scurl,
  title  = {scURL: Uncertainty-Sharpened Representation Learning for Single-cell Multi-omics Clustering},
  author = {Liu, Hongwei and Yu, Donghui and Li, Wei and Zhang, Tong and Cheng, Ching-Yu and Fu, Huazhu and Liang, Hong and Yao, Xiaohui and Cong, Shan},
  year   = {2026},
  note   = {Under review}
}
```
