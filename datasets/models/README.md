# Third-party models

This folder receives the pretrained models that LUCA runs zero-shot.
Fill it with:

```bash
uv run --project codes python codes/scripts/fetch_models.py
```

Expected layout (checked against `SHA256SUMS.sha256`):

```text
dictr/                      clone of https://github.com/vincentjzy/dictr (checkpoints/v1, checkpoints/v2)
raft/                       raft_large_C_T_SKHT_V2-ff5fadd5.pth, raft_large_C_T_V2-1bb1363a.pth
sea-raft/                   clone of https://github.com/princeton-vl/SEA-RAFT
sea-raft/models/            Tartan-C-T-TSKH-spring540x960-{S,M}.pth
```

Everything here except this file and the checksums is ignored by git.
Versions and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
