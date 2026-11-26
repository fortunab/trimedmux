# Executed methodology

The canonical detailed description is in `paper/content.tex`; the frozen machine-readable protocol is `configs/paper.yaml`.

## Task semantics

Domains have disjoint labels: histology 8, cytology 5, MRI 4. The valid joint distribution is `router_probability[d] * expert_probability[d][class]`, concatenated across the three label spaces. Hard inference runs only the selected expert. A wrong domain is always a wrong task prediction, even when two local class indices happen to coincide.

## Architecture

`src/trimed_mux/models.py` defines every layer. Teachers use residual convolutions with widths 32/64/128. Students use widths 16/32/64, two split-mixer blocks per stage, half-channel depthwise 3x3/5x5 filters, four-group pointwise convolutions, channel shuffle, and GroupNorm. A separate tiny router learns image-domain labels. The shared-encoder control uses the student encoder with three task heads and known domains.

No original named teacher, pretrained backbone, quantization, pruning, low-rank adapter, 3D model, cross-modal attention, or learned compute penalty is implemented or claimed.

## Data protocol

1. Check pinned download SHA-256 values.
2. Decode RGB and resize bilinearly to 64x64; retain decoded and model-input hashes.
3. Exclude identical model inputs with conflicting domain/class labels. Keep one representative of other duplicates, preferring the provider MRI test partition.
4. Histology: class-stratified image-level 60/20/20 split. Preserve filename-derived source/slide prefixes in the manifest. An eight-class slide-disjoint three-way split is infeasible because the background class has only two slide-prefix groups.
5. Cytology: class-stratified 60/20/20 split keeping all crops from a class-specific source-image prefix together.
6. MRI: preserve the provider test partition, then split remaining provider training images 75/25 by class. No patient metadata are available.

Split seed 2027 is fixed across all optimization seeds. `data_summary.json` records the resulting counts; approximate group allocations need not equal exact 60/20/20 image proportions. Histology slide prefixes and MRI provider identifiers are not independently verified patient IDs.

## Optimization

Teachers, students, and shared controls train for 24 epochs, the router for ten. AdamW uses learning rate 0.001, weight decay 0.0001, cosine decay, batch size 128, and four CPU threads. Training seeds are 7, 19, and 43, with documented per-domain offsets in the code. Class weights use training counts only. Teacher and student see the same augmented image during KD. Microscopy uses horizontal/vertical flips and right-angle rotations; MRI and router training use horizontal flips only.

Full KD is 0.5 weighted CE + 0.5 * temperature^2 * KL(teacher || student) + 0.1 squared L2 distance between normalized projected student and teacher features, with temperature 3. The bias-free 64-to-128 projector is trained but discarded during inference. The logit-only ablation removes feature loss; the CE control removes KD. Initial student weights and augmentation/sampling generators are paired across centralized controls.

Validation macro-F1 selects one checkpoint per run, with the earliest strict maximum retained. Shared-encoder selection averages domain macro-F1. The loader may cache all partitions in memory, but training losses and checkpoint selection use only training and validation data. Test scores are computed in the separate evaluation phase. There is no test-based architecture selection or tuning.

## Federated simulation

Each domain has five clients; balanced and class-wise Dirichlet(alpha=0.3) source-group allocations are fixed with seed 2027 plus the domain index. Here histology/MRI groups are individual images; cytology groups are source images. All clients participate for 24 rounds, each with one local epoch. Local AdamW state resets each round. Per-domain student and projector tensors are averaged by client sample count, using double-precision accumulation and FP32 model states. Public global class weights and centrally trained teachers are available to clients. The router is centralized and not transmitted in the counted updates.

Traffic is exact bidirectional tensor size over all rounds, including rounds after a selected checkpoint. No networking service, raw-data privacy guarantee, secure aggregation, or differential privacy is claimed. Teacher-sized traffic is a counterfactual payload calculation, not a teacher-federation run.

## Evaluation

Accuracy, macro-F1, macro sensitivity, and macro one-vs-rest specificity are recomputed from saved predictions. Standard deviation is across three optimization seeds on one fixed split, not uncertainty across patients. FGSM uses epsilon 0.03; PGD uses the same radius, ten steps of 0.0075, one random start, and raw [0,1] resized pixels. Routed attacks differentiate the normalized joint distribution, then score hard dispatch. This is a smooth-surrogate adaptive attack with known limits.

Resource counts distinguish resident/active parameters. MACs count Conv2d and Linear only. Latency uses one CPU thread, batch one, 30 warm-ups and 200 repetitions, excluding preprocessing and model loading. Histories, partitions, predictions, per-class counts, payloads, and latency percentiles are retained in `results/paper/`.
