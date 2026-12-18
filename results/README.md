# Results: final run of 2026-12-18

Run `overall-20261218-000339`: `codes/scripts/run_overall_uq.sh` with the 6 pre-selected models (`dictr-v2s, dictr-v1, raft-large, raft-large-ct, searaft-spring-s, searaft-spring-m`), 2 image-noise draws, on a GPU.
It covers both example pairs with all four uncertainty stages, and checks the uncertainty against known displacements (`check_field_uq.py`, without and with the filters chosen on the TIFF pair).

| Page | Pair | Opens with |
|---|---|---|
| [tif/viewer.html](overall-20261218-000339/tif/viewer.html) (56 MB) | `Referenz oben.tif` → `Test 1634N oben.tif`, SEM, 37.22 nm/px | the crack at the right, row 1030, column 2560 |
| [bmp/viewer.html](overall-20261218-000339/bmp/viewer.html) (26 MB) | `Referenz 2500 oben.bmp` → `Test 78k oben2500.bmp` | the crack, row 859, column 1536; maps over the deformed image |

Download a page and open it in any current browser; it works offline and needs no server.
Each page walks through the workflow in five steps: raw images, preprocessing, predictions and their consistency, displacement and strain with uncertainty, and the final field. "Play tour" shows everything in about 90 s.

The pages were made with

```bash
uv run --project codes python codes/scripts/view_run.py <run>/tif --pixel-size-nm 37.22 --zone-name crack --window 1030 2560
uv run --project codes python codes/scripts/view_run.py <run>/bmp --zone-name crack --window 859 1536 --backdrop deformed
```

## Summary of the final fields

From `final/report.md` of each pair. The uncertainty is the RMS distance of 12 fields (2 noise draws × 6 models) from the chosen one. It is not a confidence interval, and an error that all models share is not included.

| | TIFF pair | BMP pair |
|---|---|---|
| chosen model (best round trip) | `raft-large-ct` | `searaft-spring-s` |
| image size used (px) | 2075 × 3072 (data bar cropped) | 1536 × 2048 |
| median u / v (px) | 14.152 / −12.034 | 14.589 / −9.694 |
| median uncertainty u / v (px) | 0.176 / 0.197 | 0.381 / 0.405 |
| median uncertainty exx / eyy (% strain) | 0.565 / 0.552 | 1.564 / 1.568 |

- Consistency is not accuracy. On the TIFF check with known displacements, `searaft-spring-s` had the smallest true error, not the chosen `raft-large-ct`. `--select <model>` overrides the choice.
- Strain is noise-dominated at this window size (31 px), and a strain window that crosses a crack has no physical meaning.
- On the BMP pair the preprocessing agent reports a caveat: its synthetic calibration cases do not resemble the real pair, so the filter choice may not transfer.

Details: [uncertainty overview](../knowledge/notes/uncertainty-overview.md), [field uncertainty](../knowledge/notes/field-uq.md), [run viewer](../knowledge/notes/run-viewer.md).

## Full run

The complete run (4.7 GB: all fields, both prediction directions, uncertainty maps, joint samples, reports, `run.json` with checksums and runtimes) is published separately: [link to Google Drive](https://drive.google.com/file/d/1mP5h0DS56i33cbvtpSQA4zFNK3Mk3XdA/view?usp=sharing).
