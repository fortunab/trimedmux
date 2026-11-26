"""Generate paper tables/figures directly from complete, checked experiment artifacts."""
from __future__ import annotations
from pathlib import Path
import json
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .models import DOMAINS, CLASSES
from .objectives import classification_metrics
from .data import sha256_file

NAMES = {"histology": "Histology", "cytology": "Cytology", "mri": "MRI"}
MODE_NAMES = {"teacher": "Teacher", "ce": "Student CE", "logitkd": "Student + logit KD",
              "fullkd": "Student + full KD", "shared": "Shared encoder", "fedkd": "FedAvg skewed",
              "fediid": "FedAvg balanced", "routed": "Routed full KD"}


def generate_report(results_dir, paper_dir):
    root, paper = Path(results_dir), Path(paper_dir)
    generated, figures = paper / "generated", paper / "figures"
    generated.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    supplemental = root / "figures"
    supplemental.mkdir(exist_ok=True)
    environment = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    config = environment["config"]
    seeds = config["seeds"]
    if len(seeds) != 3:
        raise ValueError("The paper protocol requires three seeds")
    data = json.loads((root / "data_summary.json").read_text(encoding="utf-8"))
    resources = json.loads((root / "resources.json").read_text(encoding="utf-8"))
    evaluations, rows = [], []
    checks = []
    for seed in seeds:
        evaluation = json.loads((root / f"evaluation-seed-{seed}.json").read_text(encoding="utf-8"))
        if evaluation["signature"] != environment["signature"]:
            raise ValueError("Mixed experiment signatures")
        predictions = pd.read_csv(root / f"predictions-seed-{seed}.csv.gz")
        for d, (domain, classes) in enumerate(zip(DOMAINS, CLASSES)):
            for mode, attacks in evaluation["domains"][domain].items():
                for kind, metrics in attacks.items():
                    group = predictions[(predictions.domain == domain) & (predictions["mode"] == mode) & (predictions.attack == kind)]
                    recomputed = classification_metrics(group.y_true.to_numpy(), group.y_pred.to_numpy(), classes)
                    for metric in ("accuracy", "macro_f1", "sensitivity", "specificity"):
                        if abs(recomputed[metric]-metrics[metric]) > 1e-12:
                            raise ValueError(f"Prediction audit failed: {seed}/{domain}/{mode}/{kind}/{metric}")
                        rows.append({"seed": seed, "domain": domain, "mode": mode,
                                     "attack": kind, "metric": metric, "value": metrics[metric]})
                    if "routing_accuracy" in metrics:
                        rows.append({"seed": seed, "domain": domain, "mode": mode,
                                     "attack": kind, "metric": "routing_accuracy", "value": metrics["routing_accuracy"]})
                    checks.append({"seed": seed, "domain": domain, "mode": mode, "attack": kind,
                                   "predictions": len(group), "metrics_recomputed": True})
        evaluations.append(evaluation)
    tidy = pd.DataFrame(rows)
    tidy.to_csv(root / "metrics_by_seed.csv", index=False)
    stats = tidy.groupby(["domain", "mode", "attack", "metric"], sort=True).value.agg(["mean", "std", "count"]).reset_index()
    if not (stats["count"] == 3).all():
        raise ValueError("Some conditions lack one or more seeds")
    stats.to_csv(root / "summary.csv", index=False)

    def values(domain, mode, kind="clean", metric="accuracy"):
        selected = tidy[(tidy.domain == domain) & (tidy["mode"] == mode) & (tidy.attack == kind) & (tidy.metric == metric)]
        return selected.sort_values("seed").value.to_numpy()*100

    def mean(domain, mode, kind="clean", metric="accuracy"):
        return float(values(domain, mode, kind, metric).mean())

    def cell(domain, mode, kind="clean", metric="accuracy"):
        array = values(domain, mode, kind, metric)
        return rf"${array.mean():.2f}\!\pm\!{array.std(ddof=1):.2f}$"

    def write(name, text):
        (generated / name).write_text("% Generated from checked measurement files. Do not edit numbers manually.\n"+text+"\n", encoding="utf-8")

    counts = data["domains"]
    total = sum(counts[d]["total"] for d in DOMAINS)
    excluded = sum(data["original_counts"].values())-total
    parameter_ratio = np.mean([resources["domains"][d]["teacher_parameters"]/resources["domains"][d]["student_parameters"] for d in DOMAINS])
    # The hypothetical teacher-sized update is a payload reference, not an experiment.
    train_student = sum(resources["domains"][d]["student_parameters"]+64*128 for d in DOMAINS)
    traffic_ratio = resources["teacher_bank_parameters"]/train_student
    numbers = "\n".join([
        rf"\newcommand{{\HistAcc}}{{{mean('histology','fullkd'):.2f}\%}}",
        rf"\newcommand{{\CytoAcc}}{{{mean('cytology','fullkd'):.2f}\%}}",
        rf"\newcommand{{\MriAcc}}{{{mean('mri','fullkd'):.2f}\%}}",
        rf"\newcommand{{\MaxPgdAcc}}{{{max(mean(d,'fullkd','pgd') for d in DOMAINS):.2f}\%}}",
        rf"\newcommand{{\ParameterRatio}}{{{parameter_ratio:.2f}}}",
        rf"\newcommand{{\TrafficRatio}}{{{traffic_ratio:.2f}}}",
        rf"\newcommand{{\TotalImages}}{{{total:,}}}",
        rf"\newcommand{{\ExcludedImages}}{{{excluded:,}}}",
    ])
    write("numbers.tex", numbers)

    data_rows = []
    for domain, classes in zip(DOMAINS, CLASSES):
        split = counts[domain]["splits"]
        data_rows.append(f"{NAMES[domain]} & {classes} & {split['train']['n']:,} & {split['validation']['n']:,} & {split['test']['n']:,} & {split['test']['groups']:,}" + r" \\")
    write("data_table.tex", r"""\begin{table}[t]
\centering
\caption{Inputs after exact-input deduplication. Test groups are source images for cytology and image identifiers for the other datasets; they are not patient counts.}
\label{tab:data}
\small\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrrrrr}
\toprule
Domain & Classes & Train & Validation & Test & Test groups \\
\midrule
"""+"\n".join(data_rows)+r"""
\bottomrule
\end{tabular}
\end{table}""")

    clean_rows = []
    for domain in DOMAINS:
        for i, mode in enumerate(("teacher", "ce", "logitkd", "fullkd", "shared")):
            clean_rows.append(" & ".join([NAMES[domain] if i == 0 else "", MODE_NAMES[mode]] +
                              [cell(domain, mode, metric=metric) for metric in ("accuracy", "macro_f1", "sensitivity", "specificity")])+r" \\")
        if domain != DOMAINS[-1]:
            clean_rows.append(r"\midrule")
    write("clean_table.tex", r"""\begin{table}[t]
\centering
\caption{Clean expert performance with the true domain supplied. All values are percentages, mean $\pm$ sample standard deviation over three training seeds. Sensitivity and specificity are macro one-versus-rest.}
\label{tab:clean}
\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrr}
\toprule
Domain & Model & Accuracy & Macro-F1 & Sensitivity & Specificity \\
\midrule
"""+"\n".join(clean_rows)+r"""
\bottomrule
\end{tabular}
\end{table}""")

    attack_rows = []
    for domain in DOMAINS:
        for i, mode in enumerate(("teacher", "ce", "fullkd", "routed")):
            attack_rows.append(" & ".join([NAMES[domain] if i == 0 else "", MODE_NAMES[mode]]+
                               [cell(domain, mode, kind) for kind in ("clean", "fgsm", "pgd")])+r" \\")
        if domain != DOMAINS[-1]:
            attack_rows.append(r"\midrule")
    write("attack_table.tex", r"""\begin{table}[t]
\centering
\caption{Accuracy under pixel-space attacks at $\epsilon=0.03$ (mean $\pm$ sample SD, three seeds). PGD uses ten steps, step size 0.0075, and one random restart. Routed full KD is attacked through the joint router--expert distribution and evaluated with hard dispatch.}
\label{tab:attacks}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrr}
\toprule
Domain & Model & Clean & FGSM & PGD-10 \\
\midrule
"""+"\n".join(attack_rows)+r"""
\bottomrule
\end{tabular}
\end{table}""")

    communication, fed_rows, client_rows = {}, [], []
    for domain in DOMAINS:
        communication[domain] = {}
        for i, mode in enumerate(("fediid", "fedkd")):
            payloads, rounds = [], []
            for seed in seeds:
                checkpoint_path = root / "checkpoints" / f"seed-{seed}" / f"{domain}-{mode}.pt"
                ckpt = json.loads(checkpoint_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
                payloads.append(ckpt["communication_bytes"])
                rounds.append(ckpt["round"])
                part = pd.read_csv(checkpoint_path.with_suffix(".clients.csv"))
                if seed == seeds[0]:
                    client_rows.append(part.assign(allocation=mode))
            if len(set(payloads)) != 1:
                raise ValueError("Fixed-shape traffic unexpectedly differs across seeds")
            communication[domain][mode] = {"bytes": payloads[0], "selected_rounds": rounds}
            fed_rows.append(" & ".join([NAMES[domain] if i == 0 else "", "Balanced" if mode == "fediid" else "Dirichlet 0.3",
                            cell(domain, mode), cell(domain, mode, metric="macro_f1"), f"{payloads[0]/2**20:.2f}"])+r" \\")
        if domain != DOMAINS[-1]:
            fed_rows.append(r"\midrule")
    pd.concat(client_rows).to_csv(root / "client_partitions.csv", index=False)
    (root / "communication.json").write_text(json.dumps(communication, indent=2), encoding="utf-8")
    write("federated_table.tex", r"""\begin{table}[t]
\centering
\caption{Federated full-KD experts, five clients and 24 rounds. Utility is mean $\pm$ sample SD over three seeds. MiB is the total bidirectional FP32 student-plus-projector payload for one complete run, including rounds after the selected checkpoint.}
\label{tab:federated}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrr}
\toprule
Domain & Client allocation & Accuracy & Macro-F1 & MiB/run \\
\midrule
"""+"\n".join(fed_rows)+r"""
\bottomrule
\end{tabular}
\end{table}""")

    resource_rows = []
    for domain in DOMAINS:
        cost = resources["domains"][domain]
        resource_rows.append(" & ".join([NAMES[domain], f"{cost['teacher_parameters']/1000:.2f}",
                              f"{cost['student_parameters']/1000:.2f}", f"{cost['teacher_macs']/1e6:.2f}",
                              f"{cost['student_macs']/1e6:.2f}", f"{cost['routed_macs']/1e6:.2f}",
                              f"{cost['teacher_latency']['median_ms']:.2f}", f"{cost['routed_latency']['median_ms']:.2f}"])+r" \\")
    write("resource_table.tex", r"""\begin{table}[t]
\centering
\caption{Inference costs measured with protocol seed 7. T: teacher; S: full-KD student; R: router plus one student. Parameters are thousands, MACs are millions, and latency is median milliseconds on one CPU thread, batch one. Preprocessing is excluded.}
\label{tab:resources}
\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
& \multicolumn{2}{c}{Parameters (k)} & \multicolumn{3}{c}{MACs (M)} & \multicolumn{2}{c}{Latency (ms)} \\
Domain & T & S & T & S & R & T & R \\
\midrule
"""+"\n".join(resource_rows)+r"""
\bottomrule
\end{tabular}
\end{table}""")

    signed = lambda value: f"{value:+.2f}"
    kd_deltas = [mean(d,"fullkd")-mean(d,"ce") for d in DOMAINS]
    feature_deltas = [mean(d,"fullkd")-mean(d,"logitkd") for d in DOMAINS]
    shared_deltas = [mean(d,"shared",metric="macro_f1")-mean(d,"ce",metric="macro_f1") for d in DOMAINS]
    skew_deltas = [mean(d,"fedkd")-mean(d,"fediid") for d in DOMAINS]
    skew_f1_deltas = [mean(d,"fedkd",metric="macro_f1")-mean(d,"fediid",metric="macro_f1") for d in DOMAINS]
    route_accuracies = [mean(d,"routed",metric="routing_accuracy") for d in DOMAINS]
    route_gaps = [mean(d,"routed")-mean(d,"fullkd") for d in DOMAINS]
    pgd = [mean(d,"fullkd","pgd") for d in DOMAINS]
    fgsm = [mean(d,"fullkd","fgsm") for d in DOMAINS]
    costs = [resources["domains"][d] for d in DOMAINS]
    traffic_mib = sum(communication[d]["fedkd"]["bytes"] for d in DOMAINS)/2**20
    names = "histology, cytology, and MRI, respectively"
    if min(kd_deltas) > 0:
        kd_interpretation = "All three mean changes are positive in these runs, but the small seed count does not establish a universal distillation benefit."
    elif max(kd_deltas) < 0:
        kd_interpretation = "The label-only students are stronger at this operating point; adding a teacher is not justified by accuracy alone."
    else:
        kd_interpretation = "The direction depends on the dataset; these experiments do not support a uniform distillation improvement."
    slow = [NAMES[d] for d in DOMAINS if resources["domains"][d]["routed_latency"]["median_ms"] >= resources["domains"][d]["teacher_latency"]["median_ms"]]
    latency_interpretation = ("Routed inference is slower than the teacher for " + ", ".join(slow) +
                              ", showing that lower MACs do not necessarily reduce CPU latency.") if slow else "Routed median latency is lower than teacher latency on each domain on this machine; these timings are not edge-device benchmarks."
    discussion = rf"""\subsection{{Predictive Utility and Routing}}
Table~\ref{{tab:clean}} reports all centralized controls. Relative to identical label-only students, full distillation changes mean accuracy by {', '.join(map(signed,kd_deltas))} percentage points for {names}. Adding feature matching to logit-only KD changes accuracy by {', '.join(map(signed,feature_deltas))} points. {kd_interpretation} The shared encoder changes macro-F1 relative to separate label-only students by {', '.join(map(signed,shared_deltas))} points, so representation sharing and routing should be treated as separate design choices.

The image router's clean domain accuracies are {', '.join(f'{v:.2f}' for v in route_accuracies)}\%, in the same domain order. Hard routing changes full-KD task accuracy by {', '.join(map(signed,route_gaps))} points relative to oracle dispatch. This measures the cost of inferred domain identity; it does not demonstrate cross-domain diagnostic transfer.

\subsection{{Adversarial Stress Tests}}
Table~\ref{{tab:attacks}} and Fig.~\ref{{fig:attacks}} report measured accuracies under the specified attacks. Full-KD expert FGSM accuracy is {', '.join(f'{v:.2f}' for v in fgsm)}\%; PGD-10 accuracy is {', '.join(f'{v:.2f}' for v in pgd)}\% for {names}. These are accuracies over the complete test sets, including initially incorrect images. The joint router--expert attack also evaluates routing failures. Distillation and sparse execution alone do not establish adversarial protection, and retention ratios are not used as robustness guarantees.

\begin{{figure}}[t]
\centering
\includegraphics[width=\textwidth]{{figures/attack_accuracy.pdf}}
\caption{{Accuracy on clean images and under FGSM or ten-step PGD at $\epsilon=0.03$. Error bars show sample standard deviation across three optimization seeds on one fixed split.}}
\label{{fig:attacks}}
\end{{figure}}

\subsection{{Federation and Resource Trade-offs}}
Table~\ref{{tab:federated}} compares the same distillation objective under balanced and label-skewed clients. Skew changes accuracy by {', '.join(map(signed,skew_deltas))} percentage points for {names}, relative to balanced allocation. The corresponding macro-F1 changes are {', '.join(map(signed,skew_f1_deltas))} points; MRI's small accuracy increase therefore coexists with worse class-balanced performance. The centralized reference in Table~\ref{{tab:clean}} uses a persistent AdamW optimizer, whereas local AdamW state is reset each federated round; centralized--federated gaps therefore combine optimization and partition effects. Neither simulated allocation is evidence of inter-hospital robustness.

The three student experts contain {resources['student_bank_parameters']:,} inference parameters in total; including the router gives {resources['routed_resident_parameters']:,} resident parameters, compared with {resources['teacher_bank_parameters']:,} for the teacher bank. Student parameter counts are about \ParameterRatio{{}} times smaller per task. The shared-encoder control has {resources['domains']['histology']['shared_parameters']:,} parameters in total and a smaller resident footprint than the bank, with its utility reported in Table~\ref{{tab:clean}}. Table~\ref{{tab:resources}} separates storage from arithmetic and latency. {latency_interpretation} Executing every student for a dense joint distribution costs additional computation; all timing distributions, including that control, are included in the artifacts.

One complete label-skewed federated run across all three domains transmits {traffic_mib:.2f} MiB in the defined tensor-only accounting. A teacher-sized FP32 payload at the same participation and round counts would be \TrafficRatio{{}} times larger. This is a size comparison, not an observed convergence or network-speed gain; initial teacher distribution and infrastructure costs are outside the accounting.
"""
    write("results_text.tex", discussion)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(4.8, 2.25), sharey=True)
    palette = {"teacher": "#253b68", "ce": "#cc6e25", "fullkd": "#257b64", "routed": "#8459a6"}
    markers = {"teacher": "o", "ce": "s", "fullkd": "^", "routed": "D"}
    styles = {"teacher": "-", "ce": ":", "fullkd": "-.", "routed": "--"}
    for ax, domain in zip(axes, DOMAINS):
        for mode in ("teacher", "ce", "fullkd", "routed"):
            series = [values(domain, mode, k) for k in ("clean", "fgsm", "pgd")]
            ax.errorbar(range(3), [a.mean() for a in series], yerr=[a.std(ddof=1) for a in series],
                        label=MODE_NAMES[mode], color=palette[mode], marker=markers[mode], markersize=3,
                        linewidth=1.2, capsize=2, linestyle=styles[mode])
        ax.set_xticks(range(3), ["Clean", "FGSM", "PGD"])
        ax.set_title(NAMES[domain]); ax.set_ylim(-2, 102); ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, .22, 1, 1), w_pad=.4)
    for folder in (figures, supplemental):
        fig.savefig(folder / "attack_accuracy.pdf", bbox_inches="tight")
        fig.savefig(folder / "attack_accuracy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Supplemental client-label distributions from the fixed partition, not an additional run.
    clients = pd.concat(client_rows)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.7))
    for ax, domain, count in zip(axes, DOMAINS, CLASSES):
        selected = clients[(clients.domain == domain) & (clients.allocation == "fedkd")]
        matrix = pd.crosstab(selected.client, selected.label).reindex(index=range(config["federation"]["clients"]), columns=range(count), fill_value=0).fillna(0)
        matrix.to_csv(root / f"client-label-counts-{domain}.csv")
        fractions = matrix.to_numpy()/np.maximum(matrix.to_numpy().sum(1, keepdims=True), 1)
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_title(NAMES[domain]); ax.set_xlabel("Class index"); ax.set_ylabel("Client")
        ax.set_xticks(range(count)); ax.set_yticks(range(config["federation"]["clients"]))
    fig.colorbar(im, ax=axes, fraction=.025, pad=.03, label="Within-client class fraction")
    fig.subplots_adjust(wspace=.35, right=.85, bottom=.2)
    fig.savefig(supplemental / "client_label_skew.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    audit = {"signature": environment["signature"], "seeds": seeds, "metric_checks": checks,
             "all_prediction_metrics_match": True, "condition_count": len(checks),
             "report_generator_sha256": sha256_file(Path(__file__)),
             "input_manifest_sha256": data["manifest_sha256"],
             "generated_files": {p.name: sha256_file(p) for p in generated.glob("*.tex")}}
    (root / "validation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    per_class = []
    for evaluation in evaluations:
        for domain in DOMAINS:
            for mode, attacks in evaluation["domains"][domain].items():
                for kind, metrics in attacks.items():
                    per_class.extend({"seed": evaluation["seed"], "domain": domain, "mode": mode, "attack": kind, **item}
                                     for item in metrics["per_class"])
    pd.DataFrame(per_class).to_csv(root / "per_class_metrics.csv", index=False)
    print("REPORT VERIFIED", len(checks), "prediction groups;", total, "distinct model inputs", flush=True)
    return audit
