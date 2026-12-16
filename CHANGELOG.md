# Changelog

All _major_ changes to this project will be documented in this file.

The project previously used date-based versioning, but is using version numbers since v0.2.0

## Unreleased

### Added
- `sfrd.lineitems` exports `fit_model`, `background_offset_distributions`, `box_crop`, `hog_features`, `class_balance_weights` and the `fit_model` helpers (`skipped_fields`, `fields_before`, `fields_after`, `top_k_edges_per_box`, `prune_dominated_edges`).
- `fit_model(..., return_edges=True)` also returns the chosen chain edges and the solver status.
- `sfrd.annotations_vrdu.line_item_fields_from_meta()` and `record_to_pages(..., keep_pages_without_line_items=True)`.

- `sfrd.lineitems.preprocessing`: glue OCR sub-tokens without whitespace between them (e.g. a date tokenized as `05`, `/`, `26`, `/`, `20`) into words before the potentials. Training pages are cut at annotated label changes (`glue_training_page`), the test page where the token level unary potential confidently changes label (`glue_test_annotation`). This fixes most line items that lost tokens to a fragmented neighbouring chain.
- `sfrd.lineitems.postprocessing.drop_small_line_items`: drop fitted line items with fewer fields than any training line item (header rows, totals, addresses).
- OCR units from `sfrd.annotations_vrdu.ocr_boxes()` have a `glued` flag, and pages from `record_to_pages()` have `line_item_texts`, the annotated VRDU field texts of every line item on the page.
- `sfrd.lineitems.tests`: `--no_glue`, `--glue_min_prob` and `--keep_small` options.

### Changed
- The k-NN geometry features of the unary potential are the box corners `x0, y0, x1, y1` plus width and height `w, h` (previously `x, y, w, h`). `DEFAULT_KNN_WEIGHTS` and the `weights` argument of `unary_potential()` / `fit_unary()` use these keys; unknown keys (including the old `x`, `y`) raise a `ValueError`.
- `sfrd.lineitems.optimization.fit_model` solves the labeling with HiGHS (`highspy`) instead of CP-SAT: the same optimum, solved several times faster.
- `sfrd.lineitems.tests` scores line items by exact string matching of every field against the annotated VRDU texts (previously the sets of OCR units were compared, which does not check the extracted text and does not work for glued units).
- The top-level `sfrd` names are imported lazily, so `import sfrd.lineitems` no longer loads the alignment stack (torch, numba, SimpleITK, ...). `from sfrd import align_pages` etc. work as before.

## v0.2.0

### Added
- GitHub Actions workflow for publishing to PyPI

### Changed
- Dependencies changed to point to published NAF packages on PyPI

### Fixed
- N/A

## 2026-10-15

### Added
- `--print_recognized` prints the recognized text of every text line (image, label, confidence, text) while processing, via `tqdm.write` so the progress bar stays intact. Lines are printed when an image finishes, so the order follows completion, not image order.
- Text recognition can use a cyrillic model alongside the main one, with script classification choosing between them per line (optional; see the nafrec options `--cyrillic_recognition_model_path`, `--cyrillic_processor_path`, `--script_classification_model_path`).
- Options not recognized by `structuralizer` are passed on to nafrec, so all nafrec options (e.g. `--device`, `--gpu_ids`, `--detector paddle`, PP-OCR models, fp16) are available on the SfRD command line. Mistakes in them are reported before the alignment step starts.
- SfRD can run on CPU (nafrec's `--device cpu`); a GPU is no longer required.

### Changed
- Text line detection and recognition now use [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) instead of the old nafhtr (RF-DETR + TrOCR) pipeline. nafrec starts and manages the model workers; SfRD keeps its own CPU workers.
- The pipeline options of SfRD were removed in favor of the equivalent nafrec options: `--text_batch_size` is now `--trocr_batch_size`, `--gpu_in_flight_limit` is `--inference_in_flight_limit`, `--segmentation_tilesize` is `--tile_size`, `--segmentation_tileoverlap` is `--tile_overlap`, and `--segmentation_overallsize` is derived from `--tile_size`, `--tiles_across` and `--tile_overlap` (768 without tiling). `--detection_model_path`, `--recognition_model_path`, `--workers_per_gpu` and the threshold options keep their names, but nafrec now requires `--processor_path` as well as `--recognition_model_path` (SfRD used to use the model path for both). `--recognition_model_revision` was removed.
- `--cpu_processes` now only sets the number of SfRD CPU workers (the default is what nafrec would use).
- Abbreviated options (e.g. `--disreg`) are no longer accepted, so that they can't swallow an option meant for nafrec.

### Fixed
- N/A

## 2026-08-20

### Added
- Added heuristic and exact solvers for refining bounding boxes
- Added template suggestion feature, which finds the most central nodes in the connected components of the alignment graph.

### Changed
- N/A

### Fixed
- N/A

## 2026-07-22

### Added
- Added option to disregard RF-DETR results for regions, text lines or both (using only SfRD and annotations)

### Changed
- N/A

### Fixed
- N/A

## 2026-06-24

### Added
- Added Label Studio ML backend for preannotations
- Added CVAT preannotation script. CVAT is less suitable for SfRD annotations because it doesn't have multiselect functionality.

### Changed
- N/A

### Fixed
- N/A

## 2026-06-12

### Added
- Added fine-grained deformation correction based on thin plate splines (TPS)
- Improved config loading and made more tolerant config for deformed materials

### Changed
- Modified changelog format.

### Fixed
- N/A

## 2026-05-22

### Added
- Initial project structure.
- Basic configuration and documentation.

### Changed
- N/A

### Fixed
- N/A