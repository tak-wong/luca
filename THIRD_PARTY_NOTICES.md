# Third-party models

LUCA does not include any third-party model code or weights.
`codes/scripts/fetch_models.py` downloads them from their authors into `datasets/models/` (git-ignored).
Each keeps its own licence; read it before you redistribute weights or results.
The torchvision documentation notes that pretrained weights may also carry the terms of the datasets they were trained on.

| Model ID (`datasets/models/`) | Used by members | Source | Version | Licence |
|---|---|---|---|---|
| `dictr` | `dictr-v1`, `dictr-v2s` (also `dictr-v2u*`) | <https://github.com/vincentjzy/dictr>, checkpoints in the repository | commit `e89606ec215cd58be2a61b6d5a3af66f786d2f48` | Apache-2.0 |
| `sea-raft` | `searaft-spring-s`, `searaft-spring-m` | code <https://github.com/princeton-vl/SEA-RAFT>; weights from Hugging Face `MemorySlices/Tartan-C-T-TSKH-spring540x960-{S,M}` (or the Google Drive folder in the SEA-RAFT README) | commit `9137517ba24e628442aec097d3afe71d03503b75` | BSD-3-Clause |
| `raft` | `raft-large`, `raft-large-ct` (also `raft-small`) | torchvision weights from <https://download.pytorch.org/models/> | `raft_large_C_T_SKHT_V2-ff5fadd5.pth`, `raft_large_C_T_V2-1bb1363a.pth` | BSD-3-Clause |

The expected SHA-256 sums are in `datasets/models/SHA256SUMS.sha256`.

## Papers

- DICTr: [Transformer based deep learning for digital image correlation](https://doi.org/10.1016/j.optlaseng.2024.108568), Optics and Lasers in Engineering, 2025; [Unsupervised Transformer-based deep learning for digital image correlation and digital volume correlation](https://doi.org/10.1016/j.optlastec.2026.114939), Optics & Laser Technology, 2026.
- SEA-RAFT: [arXiv:2405.14793](https://arxiv.org/abs/2405.14793).
- RAFT: [arXiv:2003.12039](https://arxiv.org/abs/2003.12039).
