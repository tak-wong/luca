---
dataset_id: example
staged_by: Tak Ming Wong
staged_on: 2026-12-14
status: draft            # draft | in-use | archived
---

# Example image pairs (reference and loaded state)

The four image files are in this folder (CC BY 4.0, see `LICENSE`); `codes/env.sh` makes `datasets/` the default data root.
Load them with `rficlib.paths.dataset_dir("example")`.

## Origin
- Source (hackathon, lab, facility, publication) and instrument: TODO
- Acquisition date(s): TIFFs 3 Feb 2014 according to the files, `Referenz oben.tif` 16:23:15 and `Test 1634N oben.tif` 15:27:28. The reference is therefore stamped later than the loaded state; to be clarified. BMPs: TODO (file modification times are 2026-11-30)
- Original location (not accessible to agents): TODO

## Content
- Imaging modality (e.g. SEM, optical microscopy, X-ray, synthetic): TIFFs SEM, from the Zeiss metadata in the files (TIFF tag 34118): magnification 1.00 K X, working distance 17.0 and 17.1 mm, noise reduction "Line Avg". BMPs: TODO, no metadata
- Pixel size (with unit), image size, bit depth: TIFFs 37.22 nm (nominal, from the metadata; image width 114.3 µm), not checked independently; BMPs TODO; image size and bit depth per file below (read from the file headers).
- Sample and speckle pattern: TODO
- Loading: test type, load steps or frames, reference/deformed image pairing: TODO. The file names suggest two pairs (unconfirmed): `Referenz oben.tif` with `Test 1634N oben.tif`, and `Referenz 2500 oben.bmp` with `Test 78k oben2500.bmp` ("Referenz" = reference, "oben" = top; meaning of "1634N", "78k", "2500" TODO).
- Ground truth (imposed displacement field, reference DIC result, none) and how it was obtained: TODO
- Format (TIFF stack, HDF5, PNG, …) and internal layout:

| File | Format | Width × height (px) | Bit depth | Size (bytes) |
|---|---|---|---|---|
| `Referenz oben.tif` | TIFF, uncompressed, palette | 3072 × 2304 | 8 bit | 7104862 |
| `Test 1634N oben.tif` | TIFF, uncompressed, palette | 3072 × 2304 | 8 bit | 7104864 |
| `Referenz 2500 oben.bmp` | BMP, uncompressed | 2048 × 1536 | 24 bit | 9437238 |
| `Test 78k oben2500.bmp` | BMP, uncompressed | 2048 × 1536 | 24 bit | 9437238 |

- Files and checksums: see `SHA256SUMS.sha256` (verify with `cd "$RFIC_DATA_ROOT/example" && sha256sum -c "$RFIC_ROOT/datasets/example/SHA256SUMS.sha256"`).

## Processing applied before staging
- TODO

## Known issues and uncertainties
- File names contain spaces; quote paths in shell commands.
- Pairing, load values and the pixel size of the BMPs are not documented yet (see TODOs above).
- TIFF palette (both TIFFs, observed 2026-12-15): the 256-entry palette is the identity gray ramp except every 9th entry (indices 9, 18, …, 243), which holds a display colour (for example 81 → (0, 0, 128), 243 → (255, 255, 255)). Use the palette indices as gray values; converting through the palette (e.g. Pillow `convert("L")`) corrupts about 9 % of the pixels. See `codes/notebooks/001_start_example.ipynb`.
- The colour slots are under-populated in the index histogram (e.g. index 81: 0.41 % of pixels vs. 2.4 % and 1.2 % at 80 and 82), so the stored values were probably re-quantised around these slots before saving; cause TODO.
- Index 243 fills a band at the bottom of both TIFFs (rows ≈ 2075–2298 of 2304, full width; 8.44 % of pixels), most likely a burned-in data bar. Crop it before correlation; content and exact extent TODO. Rows 2072–2074 above it are black (observed 2026-12-17) and stay in the image after the automatic crop at row 2075; see `knowledge/notes/raw-image-uq.md`.
- **Artefacts** (both TIFFs, observed 2026-12-17): the image content jumps by about 0.5 px between columns and 0.3 px between rows every 128 px (first pixel after the seam: column mod 128 = 123, row mod 128 = 0). This creates false stripes in DIC fields. No clear periodic seam in the BMPs. Cause TODO. See `knowledge/notes/tiff-artefacts.md`.
- BMPs: all three RGB channels are equal, so the first channel is the gray image; no bottom band was checked for yet (TODO).

## Permissions
- Licence / data policy: CC BY 4.0 (decided by Tak Ming Wong on 2026-12-18 for the public LUCA release, which ships the four images).
- Attribution: the LUCA authors (see `CITATION.cff` of the public repository https://github.com/tak-wong/luca).
