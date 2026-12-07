# Technical decisions for team alignment

Each entry records the decision, its reason, and the owners affected. Development results use validation classes only. Final test evaluation follows the team's hyperparameter freeze.

## Attribute representation
**Decision:** Use original_att / 100 for Stage.attributes; retain raw.att as attributes_l2 for a separate control. Keep the chosen representation consistent across stages.

**Reason:** Annotator fractions match the specification. Per-class L2 scaling changes the input geometry and removes magnitude information.

**Affects:** A's loader and PCA+CCA; C's attribute model and reporting.

## Compatible Stage extension
**Decision:** Append attributes_l2 with default None; preserve all existing fields.

**Reason:** Existing callers, including B's synthetic make_stage, must continue to construct Stage without the new argument.

**Affects:** A, B and C through the shared data contract.

## Token-ID TF-IDF
**Decision:** Fit TF-IDF directly on training token-ID sequences, using the same unknown-token mapping and 30-token truncation as the neural encoders.

**Reason:** Re-tokenizing raw strings would let the linear baseline use different text information. The vocabulary remains training-class-only, with frequency threshold two.

**Affects:** A's text and CCA implementation; B's text inputs.

## Centered PCA and effective output dimensions
**Decision:** Center both image and text inputs. CCA outputs the selected number of canonical directions, without artificial padding to 256 dimensions.

**Reason:** Independent PCA retains high-variance directions; CCA then aligns the two views. Class-attribute rank is at most fit-class count minus one: 99 on validation and 149 after final refitting.

**Affects:** A's linear models; C must infer the embedding width from arrays.

## Ridge CCA solver
**Decision:** Use covariance inverse square roots and an SVD in NumPy, with the same ridge strength on both within-view covariances.

**Reason:** The required ridge parameter is not exposed by scikit-learn's CCA estimator (documented as Mode B PLS). This motivates an explicit ridge solver.

**Affects:** A's implementation and method description. [Estimator reference](https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.CCA.html).

## Temporary model-selection accuracy
**Decision:** Temporarily use scripts.run_cca._tmp_accuracy: compute accuracy within each candidate class, then take the unweighted mean across classes.

**Reason:** This is the protocol's selection criterion. P@50 and R@1/5/10 are reporting metrics and do not determine early stopping. An imbalanced hand-calculated test passes; the comparison against C activates automatically when the stub is replaced.

**Affects:** A's validation scripts and C's evaluator. Once C lands, run the comparison, replace the temporary callback, and remove the temporary function after dependent callers migrate.

## Saved inputs for offline retrieval evaluation
**Decision:** Save normalized image/text embeddings, prototypes, labels, txt_img_idx, evaluation classes, stage, seed and JSON configuration for every neural run, together with its best checkpoint and predictions.

**Reason:** The text-to-image row mapping is required for instance recall; embeddings alone are insufficient. Attribute archives omit text arrays to remain pickle-free; metric_inputs supplies None for the evaluator.

**Affects:** A creates the artifacts; C can compute retrieval later without retraining. Large archives and checkpoints stay in ignored local directories, so their handoff requires a separate agreed transfer.

## Validation-selected PCA+CCA settings
**Decision:** Description: image PCA 128, text PCA 128, canonical dimension 64, ridge 0.01. Attribute: image PCA 256, effective attribute PCA 99, canonical dimension 64, ridge 3.

**Reason:** The original 108-trial grid selected attribute 128/99/32/0.1 at the ridge boundary. Expanding attribute ridge to 0.3/1/3/10/30/100 improved the validation score; the 210-trial combined selection is in results/cca_val_selection.json. The description setting did not change.

**Affects:** A's linear baselines; B and C when assembling comparisons. The description ridge grid covered 0.001-0.1; the attribute ridge grid covered 0.001-100.

## Ablation (c) execution order
**Decision:** Run the required 36 one-factor trials first: descriptions 1/2/5/10 at full image count, then image fractions 0.25/0.5 at ten descriptions, with LSTM/BoW and seeds 0/1/2. Keep 36 interior trials optional.

**Reason:** The one-factor plan addresses both requested axes and permits separate plots without spending the full grid budget. A timed full-data LSTM pilot took about 26 seconds including fitting and artifact creation, excluding common data loading.

**Affects:** A's experiment schedule and reporting. Training still calls B's unchanged TrainConfig and fit.

## What the text-amount ablation holds fixed
**Decision:** Keep the stage vocabulary and all validation descriptions fixed. desc_per_image limits sampled training descriptions; image_fraction limits stratified training images. One epoch samples one description per retained image.

**Reason:** This follows B's existing training contract and isolates the optimizer's exposure. Vocabulary construction still uses all training-class descriptions.

**Affects:** A's interpretation of ablation (c); B and C when comparing experiment definitions.

## Epoch cap evidence
**Decision:** Retain the recommended 100-epoch cap for the initial batch, and report best_epoch == 100 and actual stopping at the cap separately by encoder.

**Reason:** A binding cap could bias the LSTM/BoW comparison. Generated counts are in results/ablation_c_cap_audit.json; any affected runs require a larger cap before drawing conclusions.

**Affects:** A's ablation and B's training-policy discussion. No B implementation is changed.

## Prototype interpretation and leakage diagnostic
**Decision:** Keep the specified all-description class prototypes, and report a leave-one-image-out diagnostic separately.

**Reason:** Fitting-scope checks pass for all five objects, but including a query's own descriptions changes validation accuracy. The measured reduction is 1.03 percentage points. Validation prototypes average 471 descriptions, not the rough 590 estimate for the whole dataset.

**Affects:** A's methods and discussion; C's eventual reporting. Full measurements are in results/a_prototype_audit.json.

## Attribute normalization control
**Decision:** Compare att with original_att/100 at the selected fraction-input PCA+CCA configuration, without retuning the control.

**Reason:** This measures sensitivity to representation scaling, using the configuration selected for the fraction input.

**Affects:** A's baseline discussion and C's attribute-input consistency.

## Team-owned pending items
**Decision:** Keep seen/unseen evaluation for ablation (a) and error-overlap analysis for ablation (b) with their existing owners. A supplies temporary offline retrieval for its cached validation runs; C owns the shared evaluator. Keep final test evaluation blocked until the team's hyperparameter freeze.

**Reason:** A supplies correct held-out seen-class data, predictions and caches while avoiding conflicting edits to B/C modules.

**Affects:** B and C for their modules; all owners for final integration. MSE uses raw-feature whitened PCA, whereas learned contrastive image heads default to L2 inputs; this existing preprocessing difference must be stated in the report.

## Final test runs for B's models
**Decision:** The final test runs cover five description models, each listed in results/b_selected.json with its config and test_epochs:

| Key | Role | Test epochs |
| --- | --- | ---: |
| infonce_lstm | main model | 20 |
| infonce_bow | main model | 14 |
| mse_lstm | main model | 24 |
| infonce_lstm_linear | ablation (d) | 21 |
| infonce_bow_linear | ablation (d) | 19 |

Each run refits on the 150 trainval classes with `TrainConfig(**{**entry["config"], "epochs": entry["test_epochs"]})` for seeds 0, 1, 2. It never evaluates during training and evaluates the test classes once at the end. test_epochs is the median validation best epoch over seeds 0–2. `python scripts/b_runs.py record` regenerates the file from saved validation runs.

**Reason:** The team agreed on Dec 4 to run the linear-head InfoNCE models on test as well as on validation. On validation, replacing the MLP image head with a linear one improved unseen-class accuracy by 2.77 points (LSTM, 59.19 ± 0.42) and 2.87 points (BoW, 55.03 ± 0.33). The MLP-head models stay the main InfoNCE models, as in the specification. The linear-head models are the ablation (d) control. Everything was selected on validation classes only; see results/b_ablation_summary.md.

**Affects:** C's final-run script, which should iterate over every key in b_selected.json; the report's results and ablation tables.

## Reproducing neural runs
**Decision:** Run every final neural experiment on CPU on one machine with a fixed `torch.set_num_threads` value, and record it in `extra.threads`.

**Reason:** With the same seed, results differ between CPU and MPS and between CPU thread counts. On this hardware CPU is also faster than MPS. b_selected.json stores val_threads for each model.

**Affects:** C's final runs and the README reproduction instructions.

## Temporary offline retrieval and migration to C
**Decision:** Compute A's 38 validation retrieval records with scripts/compute_retrieval.py, keeping them in seed<k>_retrieval.json sidecars. Tables identify this temporary source. Compare all five metrics with C's evaluator before migrating callers and deleting the temporary implementation. B runs the same evaluator on B's locally saved embeddings.

**Reason:** Saved normalized embeddings and txt_img_idx support exact-image recall without retraining. Recomputed accuracy matches the original 38 run records within 1e-6. The new synthetic comparison test activates automatically when C's evaluate is implemented.

**Affects:** A's tables and discussion, B's local retrieval calculation, and C's evaluator. The shared load_results currently matches seed*.json, including sidecars. A's scripts use scripts/a_result_io.py to select only seed<integer>.json and join retrieval in memory. B/C should apply the same exact-filename distinction when reading this layout; A has left the shared reader unchanged.

## Paired validation comparisons
**Decision:** Match seeds 0/1/2 within each controlled configuration and report differences in percentage points, paired t and Wilcoxon tests, exact two-sided sign-flip tests, and seeded BCa intervals. Report both the 18 ablation (c) differences and the six configuration means; include the five-versus-ten comparison and B's ablation (d).

**Reason:** The variation of paired differences answers the encoder/head comparison directly. Reused seeds and configurations limit independence in pooled inference. Three pairs give a minimum exact two-sided p-value of 0.25. Tests are exploratory and unadjusted for multiplicity; a deterministic CCA score is a fixed reference for one-sample comparisons.

**Affects:** A's generated statistics and discussions, B's interpretation of validation comparisons, and C's final report. scripts/paired_stats.py is the source for all reported differences and intervals.

## Attribute dimensions after trainval refitting
**Earlier fit-only check:** Refit on the 150 trainval classes with the saved requested width of 128 attribute PCA directions. The measured centered class-attribute rank is 149; the selected effective dimension is 128.

**Reason:** The validation fit was capped at 99 by its 100 classes. The larger trainval rank permits the original 128-direction request. Increasing it to 149 would change the selected hyperparameter.

**Affects:** A's fit-only smoke test and C's final refit. results/a_trainval_fit_dry_run.json records fresh vocabulary/TF-IDF/PCA/CCA fitting; inference methods were disabled, and no test predictions or metrics were computed.

## Official C evaluation

The earlier fit-only protocol check retained the requested 128 attribute
directions. For the official test refit, the confirmed attribute PCA width was
99, and description TF-IDF PCA remained 128. We retained 64 canonical
directions in each CCA fit. Neural models were refit with the validation-selected
epoch counts on CPU using three PyTorch threads per run. The attribute MLP used
its median validation best epoch of seven.

The final batch evaluates each fitted model and seed once on the official
test gallery. For full description validation metrics, we replayed the
original seeds to their already recorded best epochs before computing
retrieval, without selecting new settings. The final report uses the saved
outputs and compares the two PCA+CCA modalities by paired photo filename.
