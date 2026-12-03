# Technical decisions for team alignment

Each entry records the decision, its reason, and the owners affected. Development results use validation classes only. No final test evaluation or push has been performed.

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

**Reason:** The required ridge parameter is not exposed by scikit-learn's CCA estimator (documented as Mode B PLS). This motivates an explicit ridge solver; it does not invalidate unregularized CCA.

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

**Affects:** A's linear baselines; B and C when assembling comparisons. These are validation selections, not final test scores; the two sides have different search budgets.

## Ablation (c) execution order
**Decision:** Run the required 36 one-factor trials first: descriptions 1/2/5/10 at full image count, then image fractions 0.25/0.5 at ten descriptions, with LSTM/BoW and seeds 0/1/2. Keep 36 interior trials optional.

**Reason:** The one-factor plan addresses both requested axes and permits separate plots without spending the full grid budget. A timed full-data LSTM pilot took about 26 seconds including fitting and artifact creation, excluding common data loading.

**Affects:** A's experiment schedule and reporting. Training still calls B's unchanged TrainConfig and fit.

## What the text-amount ablation holds fixed
**Decision:** Keep the stage vocabulary and all validation descriptions fixed. desc_per_image limits sampled training descriptions; image_fraction limits stratified training images. One epoch samples one description per retained image.

**Reason:** This follows B's existing training contract and isolates the optimizer's exposure. It is not a restriction on every preprocessing resource: vocabulary construction still uses all training-class descriptions.

**Affects:** A's interpretation of ablation (c); B and C when comparing experiment definitions.

## Epoch cap evidence
**Decision:** Retain the recommended 100-epoch cap for the initial batch, and report best_epoch == 100 and actual stopping at the cap separately by encoder.

**Reason:** A binding cap could bias the LSTM/BoW comparison. Generated counts are in results/ablation_c_cap_audit.json; any affected runs require a larger cap before drawing conclusions.

**Affects:** A's ablation and B's training-policy discussion. No B implementation is changed.

## Prototype interpretation and leakage diagnostic
**Decision:** Keep the specified all-description class prototypes, and report a leave-one-image-out diagnostic separately.

**Reason:** Fitting-scope checks pass for all five objects, but including a query's own descriptions changes validation accuracy. The measured reduction is about 1.03 percentage points, slightly above the proposed one-point threshold; it must not be dismissed. Validation prototypes average 471 descriptions, not the rough 590 estimate for the whole dataset.

**Affects:** A's methods and discussion; C's eventual reporting. Full measurements are in results/a_prototype_audit.json.

## Attribute normalization control
**Decision:** Compare att with original_att/100 at the selected fraction-input PCA+CCA configuration, without retuning the control.

**Reason:** This measures sensitivity to representation scaling. It does not compare two independently optimized pipelines.

**Affects:** A's baseline discussion and C's attribute-input consistency.

## Team-owned pending items
**Decision:** Leave seen/unseen evaluation for ablation (a), retrieval metrics, and error-overlap analysis for ablation (b) with their existing owners. Keep final test evaluation blocked until the team's hyperparameter freeze.

**Reason:** A supplies correct held-out seen-class data, predictions and caches while avoiding conflicting edits to B/C modules.

**Affects:** B and C for their modules; all owners for final integration. MSE uses raw-feature whitened PCA, whereas learned contrastive image heads default to L2 inputs; this existing preprocessing difference must be stated in the report.
