"""Pinned public inputs, exact-input deduplication, and auditable group splits."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import hashlib
import json
import re
import time
import zipfile
import torch  # Load the Torch DLLs before optional Conda pandas acceleration DLLs on Windows.
import numpy as np
import pandas as pd
from PIL import Image
import requests

from .models import DOMAINS, CLASSES

CYTOLOGY_CLASSES = ("Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate")
MRI_CLASSES = ("Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_inputs(lock_path, destination):
    """Checksums are mandatory; raw data are never added to the repository."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(lock_path).read_text(encoding="utf-8"))

    def one(item):
        target = destination / item["file"]
        if target.exists() and sha256_file(target) == item["sha256"]:
            return item["file"]
        temp = target.with_suffix(target.suffix + ".part")
        failures = 0
        if temp.exists() and temp.stat().st_size > item["bytes"]:
            raise ValueError(f"Oversized partial file: {temp}")
        while not temp.exists() or temp.stat().st_size < item["bytes"]:
            have = temp.stat().st_size if temp.exists() else 0
            finish = min(item["bytes"]-1, have+8*1024*1024-1)
            try:
                with requests.get(item["url"], headers={"Range": f"bytes={have}-{finish}"},
                                  stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        expected = f"bytes {have}-{finish}/{item['bytes']}"
                        if response.headers.get("Content-Range") != expected:
                            raise ValueError("Server returned an unexpected byte range")
                        mode = "ab"
                    elif response.status_code == 200 and have == 0:
                        mode = "wb"  # Fallback for servers without range support.
                    else:
                        raise ValueError("Server did not honor the resume offset")
                    with temp.open(mode) as stream:
                        for chunk in response.iter_content(65536):
                            stream.write(chunk)
            except requests.RequestException:
                failures += 1
                if failures > 8:
                    raise
                time.sleep(min(failures, 5))
        if sha256_file(temp) != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {item['file']}")
        temp.replace(target)
        print("Verified", target.name, flush=True)
        return target.name

    with ThreadPoolExecutor(max_workers=4) as executor:
        return list(executor.map(one, manifest["downloads"]))


def grouped_split(frame, fractions=(0.6, 0.2, 0.2), seed=2027):
    """Class-stratified source-group allocation; never split a group across sets."""
    if not np.isclose(sum(fractions), 1):
        raise ValueError("Split fractions must sum to one")
    if frame.groupby("group").label.nunique().max() > 1:
        raise ValueError("A source group has inconsistent labels")
    result = pd.Series(index=frame.index, dtype=object)
    rng = np.random.default_rng(seed)
    names = ("train", "validation", "test")
    for label in sorted(frame.label.unique()):
        part = frame[frame.label == label]
        counts = part.groupby("group").size()
        groups = counts.index.to_numpy().copy()
        rng.shuffle(groups)
        cumulative = np.r_[0, np.cumsum([counts[g] for g in groups])]
        bounds = [0]
        for fraction in np.cumsum(fractions)[:-1]:
            bounds.append(int(np.argmin(np.abs(cumulative - len(part) * fraction))))
        bounds.append(len(groups))
        for name, start, end in zip(names, bounds[:-1], bounds[1:]):
            selected = set(groups[start:end])
            result.loc[part.index[part.group.isin(selected)]] = name
    return result


def _read_records(raw, size):
    records, images, class_names = [], [], {}

    def append(content, domain, label, uid, group, provider_split="unspecified", source_id="", slide_prefix=""):
        with Image.open(BytesIO(content)) as image:
            image = image.convert("RGB")
            raw_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            array = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
        input_hash = hashlib.sha256(array.tobytes()).hexdigest()
        records.append({"row": len(records), "domain": domain, "label": label, "uid": uid,
                        "group": group, "provider_split": provider_split,
                        "source_id": source_id, "slide_prefix": slide_prefix,
                        "decoded_sha256": raw_hash, "input_sha256": input_hash})
        images.append(array.transpose(2, 0, 1))

    with zipfile.ZipFile(raw / "kather5000.zip") as archive:
        paths = sorted(n for n in archive.namelist() if n.lower().endswith((".tif", ".tiff", ".png", ".jpg")) and not n.startswith("__MACOSX"))
        folders = sorted({Path(n).parent.name for n in paths})
        if len(folders) != 8 or len(paths) != 5000:
            raise ValueError(f"Unexpected Kather archive: {len(paths)} images, {folders}")
        class_names["histology"] = folders
        for name in paths:
            label = folders.index(Path(name).parent.name)
            source_id = Path(name).name.split("_", 1)[1].split(".tif_Row_", 1)[0]
            match = re.search(r"CRC-Prim-HE-\d+", source_id)
            if match is None:
                raise ValueError(f"Cannot audit histology source prefix: {name}")
            append(archive.read(name), "histology", label, name, "histology:" + name,
                   source_id=source_id, slide_prefix=match.group(0))

    class_names["cytology"] = list(CYTOLOGY_CLASSES)
    with zipfile.ZipFile(raw / "sipakmed-crops-v1.zip") as archive:
        paths = sorted(n for n in archive.namelist() if n.lower().endswith(".bmp") and "_" in Path(n).stem)
        if len(paths) != 4049:
            raise ValueError(f"Expected 4049 SIPaKMeD crops, found {len(paths)}")
        for name in paths:
            folder_key = re.sub(r"[^a-z]", "", Path(name).parent.name.lower())
            matches = [i for i, category in enumerate(CYTOLOGY_CLASSES)
                       if re.sub(r"[^a-z]", "", category.lower()) in folder_key]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous SIPaKMeD class: {name}")
            label = matches[0]
            source_id = Path(name).stem.split("_")[0]
            group = "cytology:" + CYTOLOGY_CLASSES[label] + ":" + source_id
            append(archive.read(name), "cytology", label, name, group, source_id=group)

    class_names["mri"] = list(MRI_CLASSES)
    total = 0
    for split in ("train", "test"):
        paths = sorted(raw.glob("mri-" + split + "-*.parquet"))
        if len(paths) != 1:
            raise ValueError(f"Expected one MRI {split} parquet")
        frame = pd.read_parquet(paths[0])
        for index, row in frame.iterrows():
            uid = f"{split}:{index:05d}"
            append(row["image"]["bytes"], "mri", int(row["label"]), uid, "mri:" + uid, split)
        total += len(frame)
    if total != 6400:
        raise ValueError(f"Expected 6400 MRI images, found {total}")
    return pd.DataFrame(records), np.stack(images), class_names


def prepare_data(raw_dir, cache_dir, results_dir, image_size=64, seed=2027):
    raw, cache, results = Path(raw_dir), Path(cache_dir), Path(results_dir)
    cache.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    frame, images, classes = _read_records(raw, image_size)
    # Duplicate input detection is global, including cross-domain ambiguity.
    label_key = frame.domain + ":" + frame.label.astype(str)
    ambiguous = label_key.groupby(frame.input_sha256).nunique()
    bad = set(ambiguous.index[ambiguous > 1])
    excluded_conflicts = frame[frame.input_sha256.isin(bad)].copy()
    frame = frame[~frame.input_sha256.isin(bad)].copy()
    frame["priority"] = (frame.provider_split != "test").astype(int)
    frame = frame.sort_values(["priority", "row"], kind="stable")
    excluded_duplicates = frame[frame.duplicated("input_sha256", keep="first")].copy()
    frame = frame.drop_duplicates("input_sha256", keep="first").sort_values("row").copy()
    frame["split"] = ""
    for domain in DOMAINS:
        part = frame[frame.domain == domain]
        if domain == "mri":
            official_test = part.index[part.provider_split == "test"]
            frame.loc[official_test, "split"] = "test"
            train = part[part.provider_split == "train"]
            frame.loc[train.index, "split"] = grouped_split(train, (0.75, 0.25, 0), seed)
        else:
            frame.loc[part.index, "split"] = grouped_split(part, seed=seed)
    if (frame.split == "").any():
        raise ValueError("Some samples were not assigned a split")
    if frame.groupby("group").split.nunique().max() != 1:
        raise ValueError("Source-group leakage")
    if frame.input_sha256.duplicated().any():
        raise ValueError("Exact-input duplicate remains")
    for domain, count in zip(DOMAINS, CLASSES):
        for split in ("train", "validation", "test"):
            labels = set(frame[(frame.domain == domain) & (frame.split == split)].label)
            if labels != set(range(count)):
                raise ValueError(f"Missing class in {domain}/{split}")
    frame = frame.drop(columns="priority").reset_index(drop=True)
    old_rows = frame["row"].to_numpy()
    frame["row"] = np.arange(len(frame))
    np.save(cache / "images.npy", images[old_rows])
    frame.to_csv(cache / "manifest.csv", index=False)
    frame.to_csv(results / "data_manifest.csv", index=False)
    exclusions = pd.concat([excluded_conflicts.assign(reason="conflicting_input_labels"),
                            excluded_duplicates.assign(reason="duplicate_model_input")])
    exclusions.drop(columns=["priority"], errors="ignore").to_csv(results / "data_exclusions.csv", index=False)
    summary = {"protocol": "trimed-mux-reconstruction-v1", "image_size": image_size, "split_seed": seed,
               "original_counts": {"histology": 5000, "cytology": 4049, "mri": 6400},
               "excluded_conflicts": len(excluded_conflicts), "excluded_duplicates": len(excluded_duplicates),
               "classes": classes, "domains": {}}
    for domain in DOMAINS:
        part = frame[frame.domain == domain]
        summary["domains"][domain] = {"total": len(part), "splits": {}}
        for split in ("train", "validation", "test"):
            selected = part[part.split == split]
            summary["domains"][domain]["splits"][split] = {
                "n": len(selected), "groups": selected.group.nunique(),
                "class_counts": {str(k): int(v) for k, v in sorted(Counter(selected.label).items())}}
    summary["manifest_sha256"] = sha256_file(cache / "manifest.csv")
    summary["images_sha256"] = sha256_file(cache / "images.npy")
    histology = frame[frame.domain == "histology"]
    summary["histology_slide_prefix_class_counts"] = {
        str(slide): {str(c): int(n) for c, n in sorted(part.label.value_counts().items())}
        for slide, part in histology.groupby("slide_prefix")}
    (results / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (cache / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary
