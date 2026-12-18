# Changelog

All _major_ changes to this project will be documented in this file.

The project previously used date-based versioning, but is using version numbers since v0.2.0

## Unreleased

### Removed
- Appearance features (HoG and PCA of image crops) from the unary k-NN: `unary_potential()`, `fit_unary()` and `UnaryModel` no longer take `appearance`, `crop_box`, `crop_size`, `hog_cell`, `pca_components` or `min_pca_samples`, and `DEFAULT_KNN_WEIGHTS` has no `hog` or `pca` key. The k-NN features are the box geometry and the content feature. `box_crop()` and `hog_features()` are removed (also from the `sfrd.lineitems` exports), as are the `--appearance` options of the VRDU benchmark and `sfrd.lineitems.tests`, and `appearance` in the benchmark's prediction metadata and `--save_knn` tables. (The PCA prefiltering of page alignment is unchanged.)

### Added
- Inlier ratio gate for the graph fallback of the final alignment: `[ransac_final] graph_fallback_min_inlier_ratio` (default 0.3, 0 disables). With `graph_fallback = true`, a page whose landmark alignment fails gets its graph transform only if every pairwise alignment on its shortest path to the root has at least this inlier ratio. This lets small templates whose roots can never have landmarks (fewer pages than `min_support`) be aligned through strong pairwise edges, without aligning pages that share only a header or stamp with the root. `propagate_transforms_multi_source_dijkstra_numba()` also returns the smallest inlier ratio on every node's shortest path (a fourth return value; `template_suggestions` updated); `final_alignment_parallel()` / `final_alignment_all_roots()` take `graph_fallback_min_inlier_ratio` and `path_min_ratios`.
- `fit_model(..., single_item_labels={labels})`: at most one line item per page made of these labels (at most one chain may start at a unit with one of them). Their edges are not pruned by `prune_dominated_edges(keep_labels=...)`, since removing an edge splits a chain in two. `PreparedTraining(single_item_labels=...)`. The VRDU benchmark's standarditem mode uses it for the standard fields (and their aliases), so a page gets at most one standard field line item; the `--save_knn` training tables have `pairwise.single_item_labels`.
- `fit_model(..., presence_penalty={label: penalty})`: fields that are expected once per page are charged their penalty when no unit has them, whether or not a line item exists, and the chains charge them nothing (`optimization.chain_penalties()`). Previously a page with no standard field line item paid nothing, and a partial one paid for every missing field, so pages where one standard field was hard to find were cheaper with all of them as background. `potentials.field_presence_penalties()` scales the penalty by the fraction of training pages with the field; `PreparedTraining(presence_labels=..., presence_penalty=...)`.
- VRDU benchmark, standarditem mode: the standard fields use presence penalties (`--chain_standard_skip` restores the chain costs, `--standard_presence_penalty` sets their base penalty, default `--skip_penalty`). The `--save_knn` training tables have `pairwise.presence_penalty` and `content_model`.
- Ink is thresholded per image: `potentials.ink_threshold()` / `ink_mask()` use Otsu's threshold of each page, clipped to 32..200 (`INK_THRESHOLD = "otsu"`, `INK_THRESHOLD_RANGE`; a number gives a fixed threshold). `blank_form()` binarizes every page with its own threshold and returns 0 for template ink, 255 elsewhere.
- The blank form also uses the test pages aligned to the root (warped into its frame, images only, most inliers first, up to 64 pages in all): `Annotator(test_alignment=...)`, `Annotator.blank_test_images()`, `RootModel(blank_images=...)`, `PreparedTraining(blank_images=...)`, `training_blank_form(extra_images=...)`. `ContentModel` always uses the density, the new ink and their interaction (no density-only fallback for a single training page).
- New ink: `potentials.blank_form()` (a vote of the aligned pages: every page's ink mask is dilated by 5 px, and a pixel is template ink if more than half of the pages have ink there, so misaligned, faded or noisy pages are outvoted; a single page is its own blank form) and `potentials.new_ink_fraction()` (number of ink pixels of a box that the blank form does not explain, divided by the number of pixels of the box).
- `potentials.ContentModel`: logistic regression (class balanced) of background vs field on the training boxes of a template component, from the scaled landmark density, the new ink fraction and their interaction (landmark density alone with a single training page).
- `sfrd.lineitems` exports `fit_model`, `background_offset_distributions`, `box_crop`, `hog_features`, `class_balance_weights` and the `fit_model` helpers (`skipped_fields`, `fields_before`, `fields_after`, `top_k_edges_per_box`, `prune_dominated_edges`).
- `fit_model(..., return_edges=True)` also returns the chosen chain edges and the solver status.
- `sfrd.annotations_vrdu.line_item_fields_from_meta()` and `record_to_pages(..., keep_pages_without_line_items=True)`.

- `sfrd.lineitems.preprocessing`: glue OCR sub-tokens without whitespace between them (e.g. a date tokenized as `05`, `/`, `26`, `/`, `20`) into words before the potentials. Training pages are cut at annotated label changes (`glue_training_page`), the test page where the token level unary potential confidently changes label (`glue_test_annotation`). This fixes most line items that lost tokens to a fragmented neighbouring chain.
- `sfrd.lineitems.postprocessing.drop_small_line_items`: drop fitted line items with fewer fields than any training line item (header rows, totals, addresses).
- OCR units from `sfrd.annotations_vrdu.ocr_boxes()` have a `glued` flag, and pages from `record_to_pages()` have `line_item_texts`, the annotated VRDU field texts of every line item on the page.
- `sfrd.lineitems.tests`: `--no_glue`, `--glue_min_prob` and `--keep_small` options.

### Changed
- The `landmarks` k-NN feature of the unary potential is now the content probability P(not background) of `ContentModel` instead of the scaled landmark density, with default weight 2.0 (was 0.1). The weight key, `--landmark_weight` and the feature column name are unchanged. `UnaryModel(blank=...)` takes a precomputed blank form; `PreparedTraining` computes it once for the token and unit models.
- The k-NN geometry features of the unary potential are the centroid of the token's bounding box, `cx, cy` (previously the corners `x0, y0, x1, y1` plus width and height `w, h`, and before that `x, y, w, h`). `DEFAULT_KNN_WEIGHTS` (`cx`, `cy` default 1.0) and the `weights` argument of `unary_potential()` / `fit_unary()` use these keys; unknown keys (including the old `x0`, `y0`, `x1`, `y1`, `w`, `h`) raise a `ValueError`. `potentials.GEOMETRY_FEATURES` lists the geometry columns.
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