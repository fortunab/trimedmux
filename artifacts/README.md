# Compact inference export

`trimed_mux_seed7.pt` contains the router and the three centralized full-KD
students from protocol seed 7. It excludes all teachers, baseline models,
federated variants, optimizer states, and training-only KD feature projectors.
`trimed_mux_seed7.json` records its SHA-256, source checkpoint hashes, label
mapping, and protocol signature.

The export is selected by the predefined first seed, not by test performance.
Run it with `python scripts/predict_image.py --image /path/to/image.png`.
The script loads only the compact bank and executes one selected expert.

These weights are research artifacts, not a clinically validated product.
The router cannot reject unknown modalities and the probabilities are not
clinically calibrated. Dataset attribution and limitations remain those in
`THIRD_PARTY_NOTICES.md` and `docs/MODEL_CARD.md`; the code's MIT license does
not establish additional dataset rights.

The separate checkpoint archive contains all 60 research checkpoints if you
want to reevaluate the baselines or export another seed.
