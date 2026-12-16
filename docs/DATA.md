# Data

All source data are public. Download each file to the path shown here. The
checksums are SHA-256 unless the table says otherwise.

| Dataset | Source | Path | Checksum |
|---|---|---|---|
| Colon epithelium | [CELLxGENE file](https://datasets.cellxgene.cziscience.com/63ff2c52-cb63-44f0-bac3-d0b33373e312.h5ad) | `external_data/cellxgene/63ff2c52-cb63-44f0-bac3-d0b33373e312.h5ad` | `612e03925bd5860e1ec81b0295af40a7f9e4111638f8f41ccb2fe976f428f053` |
| Pancreatic islets | [CELLxGENE file](https://datasets.cellxgene.cziscience.com/f89a618b-fe4b-404e-bd39-7c574529b1f5.h5ad) | `external_data/cellxgene/f89a618b-fe4b-404e-bd39-7c574529b1f5.h5ad` | `7f0302126d35301770ba8a21eb773f80fe576b03617b441f92f7f6d1f114f0a5` |
| Norman activation screen | [GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344), as processed by GEARS with raw counts | any path, given as `NORMAN_SOURCE` | `23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0` |
| Adamson CRISPRi screen | [GEO GSE90546](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90546), from [scPerturb](https://zenodo.org/records/10044268) | `external_data/scperturb/AdamsonWeissman2016_GSM2406681_10X010.h5ad` | `e70fcd49808cab8d724de8d5a332940911206e1c8ef44cc7b568d048ed795c85` |
| Dixit knockout screen | [GEO GSE90063](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90063), from scPerturb | `external_data/scperturb/DixitRegev2016.h5ad` | `a448af6aa250a6cdca472d26bcba5aec857381d8aeb03024b9358aebc2d6d23e` |
| Papalexi ECCITE-seq screen | [GEO GSE153056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153056), from scPerturb | `external_data/scperturb/PapalexiSatija2021_eccite_RNA.h5ad` | `03e9602d124c261281936717d5795445805e6e704a52b0310bcde94225aa0929` |
| Papalexi surface proteins | [pertpy MuData file](https://ndownloader.figshare.com/files/36509460) | `external_data/papalexi_multimodal/papalexi.h5mu` | MD5 `419ec1f14615b4423edd6f16b65c55a7` |
| Papalexi antibody counts | GEO GSE153056 | `external_data/papalexi_multimodal/GSE153056_RAW.tar` | `ded5067ee0365da6d9f611f321fcbd5c46663a5c9ab7524ec2e9f9a729d5f56c` |
| Zebrafish axial mesoderm | [CellRank datasets](https://cellrank.readthedocs.io/) | `external_data/trajectory/zebrafish_embryogenesis_axial_mesoderm.h5ad` | `991b1f060f7f413c95b36f8e9309a43c370b9aa121d5dc6bf6b21e91a6c6342c` |

Scripts download the remaining data:

| Data | Script |
|---|---|
| Papalexi surface proteins and antibody counts | `scripts/slurm_fetch_papalexi_multimodal.sh` |
| Donor sex from the Kong, Smillie and Fasolino studies | `scripts/download_donor_records.py` |
| Lupus blood atlas, from CELLxGENE | `scripts/slurm_sle_fetch.sh` |
| Hao 2021 blood CITE-seq, from GEO GSE164378 | `scripts/slurm_sle_fetch_citeseq.sh` |

The repository does not include these datasets. It includes the saved inputs of
the Papalexi protein analysis, which [data/README.md](../data/README.md)
describes.

## Prepared benchmarks

The preparation commands are in the
[reproduction guide](REPRODUCTION.md#2-data). They write these files:

| Benchmark | Prepared file | SHA-256 |
|---|---|---|
| Colon epithelium | `external_data/prepared/colon_epithelial.h5ad` | `532261970fca1061cd00883054c86858ffdfd37e863e13a56e6ff5c2f7f6896f` |
| Pancreatic islets | `external_data/prepared/pancreas_islets.h5ad` | `02e68751d0add44ba6e6e0f694d14fbaa4413ba6ce2d5614f414474b9ff58ede` |

The scripts use fixed random seeds, so the cells, genes, splits and hidden counts
are the same in every run.
