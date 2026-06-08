import argparse
import json
import os
import pickle
from pathlib import Path

import mne
import numpy as np
import pandas as pd


EEG_CHANNELS = [
    "C3", "C4", "O1", "O2", "Cz",
    "F3", "F4", "F7", "F8", "Fz",
    "Fp1", "Fp2", "Fpz",
    "P3", "P4", "Pz",
    "T3", "T4", "T5", "T6",
    "A1", "A2",
]

TARGET_FS = 200
SEGMENT_SECONDS = 10
SEGMENT_SAMPLES = TARGET_FS * SEGMENT_SECONDS


def fix_path(path: str) -> str:
    if path.startswith("/data/datasets/"):
        return path.replace("/data/datasets", str(Path.home() / "data/datasets"), 1)
    return path


def report_id_from_path(path: str) -> str:
    return Path(path).stem


def load_report_text(path: str) -> str:
    path = fix_path(path)
    with open(path, "r", errors="ignore") as f:
        return f.read()


def load_good_channels(eeg_dir: Path, raw_stem: str):
    tsv = eeg_dir / raw_stem.replace("_eeg", "_channels.tsv")
    if not tsv.exists():
        return EEG_CHANNELS

    ch = pd.read_csv(tsv, sep="\t")
    if "status" not in ch.columns or "name" not in ch.columns:
        return EEG_CHANNELS

    good = set(ch.loc[ch["status"].astype(str).str.lower() == "good", "name"].tolist())
    return [c for c in EEG_CHANNELS if c in good]


def preprocess_one_record(raw_path, rows, out_session_dir):
    raw_path = Path(fix_path(raw_path))
    eeg_dir = raw_path.parent
    raw_stem = raw_path.stem

    raw = mne.io.read_raw_edf(raw_path, preload=True, verbose=False)

    original_fs = float(raw.info["sfreq"])

    # Keep this robust for low-sampling-rate records in S0002.
    high = min(75.0, original_fs / 2.0 - 1.0)
    if high > 0.1:
        raw.filter(l_freq=0.1, h_freq=high, verbose=False, n_jobs=1)

    if original_fs / 2.0 > 60:
        raw.notch_filter(60, verbose=False, n_jobs=1)

    available = [c for c in load_good_channels(eeg_dir, raw_stem) if c in raw.ch_names]
    raw.pick(available)

    if float(raw.info["sfreq"]) != TARGET_FS:
        raw.resample(TARGET_FS, verbose=False, n_jobs=1)

    data_existing, _ = raw[:, :]

    data = np.zeros((len(EEG_CHANNELS), data_existing.shape[1]), dtype=np.float32)
    mean = np.zeros((len(EEG_CHANNELS),), dtype=np.float32)
    std = np.ones((len(EEG_CHANNELS),), dtype=np.float32)

    for i, ch_name in enumerate(EEG_CHANNELS):
        if ch_name in available:
            src_idx = available.index(ch_name)
            data[i] = data_existing[src_idx].astype(np.float32)
            mean[i] = float(np.mean(data[i]))
            std[i] = float(np.std(data[i]) + 1e-12)

    out_session_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    source_fs = float(rows["sampling_freq"].iloc[0])

    for _, row in rows.iterrows():
        if str(row["is_bad_epoch"]).lower() != "no":
            continue

        start_sec = float(row["start_sample_index"]) / source_fs
        start = int(round(start_sec * TARGET_FS))
        end = start + SEGMENT_SAMPLES

        if end > data.shape[1]:
            continue

        seg = data[:, start:end]

        out_path = out_session_dir / f"seg_{int(row['epoch_idx'])}_{raw_path.stem}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(
                {
                    "available_channels": available,
                    "mean_eeg_data": mean,
                    "std_eeg_data": std,
                    "mean": mean,
                    "std": std,
                    "signal": seg,
                },
                f,
            )
        written += 1

    return written, available


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_csv", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--site", default="S0002")
    parser.add_argument("--num_subjects", type=int, default=3)
    args = parser.parse_args()

    out_root = Path(args.output_root)
    matched_root = out_root / "matched_eeg_recordings_report" / args.site
    split_root = out_root / "random_split_data_by_patient"

    matched_root.mkdir(parents=True, exist_ok=True)
    split_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.index_csv)

    # One row per recording/report pair.
    pairs = (
        df[["subject_id", "session_id", "raw_file_path", "report_path", "parsed_age", "parsed_gender"]]
        .drop_duplicates()
        .head(args.num_subjects)
    )

    split_rows = []

    for _, pair in pairs.iterrows():
        raw_path = fix_path(pair["raw_file_path"])
        report_path = fix_path(pair["report_path"])
        report_id = report_id_from_path(report_path)
        raw_stem = Path(raw_path).stem
        session_dir_name = f"{pair['subject_id']}_ses-{int(pair['session_id'])}"

        sample_dir = matched_root / report_id
        processed_rel = f"processed_eeg/{session_dir_name}"
        processed_dir = sample_dir / processed_rel

        rows = df[
            (df["raw_file_path"] == pair["raw_file_path"])
            & (df["report_path"] == pair["report_path"])
            & (df["session_id"] == pair["session_id"])
        ].copy()

        print(f"Processing {raw_stem} -> {report_id}")
        written, available = preprocess_one_record(raw_path, rows, processed_dir)
        print(f"  wrote {written} segments")

        report_text = load_report_text(report_path)
        report_json = {
            "extracted_eeg_section_names": ["details:"],
            "EEG_section_llm_extractions": {
                "EEG_sections": [
                    {
                        "section_name": "details:",
                        "section_text": report_text,
                    }
                ]
            },
            "extracted_clinical_section_names": [],
            "patient_history_section_llm_extractions": {
                "CLINICAL_sections": []
            },
        }

        with open(sample_dir / f"{report_id}.json", "w") as f:
            json.dump(report_json, f)

        split_rows.append(
            {
                "DeidentifiedName(Reports)": f"{report_id}.txt",
                "BDSPPatientID": str(pair["subject_id"]).replace("sub-S0002", ""),
                "SessionIDs": str(int(pair["session_id"])),
                "NumberOfSessions": 1,
                "MatchedSavePath": str(sample_dir),
                "VisitTypeDSC": "EEG",
                "Extracted_EEG_sections": "details:",
                "Number_of_Extracted_EEG_sections": 1,
                "Extracted_Clinical_sections": "",
                "Number_of_Extracted_Clinical_sections": 0,
                "Processed_EEG_Paths": processed_rel,
                "Avg_Age": pair.get("parsed_age", ""),
                "Gender": pair.get("parsed_gender", ""),
            }
        )

    split_df = pd.DataFrame(split_rows)

    # For smoke only: reuse the same tiny set for train/val/test.
    for split in ["train", "val", "test"]:
        split_df.to_csv(split_root / f"{args.site}_{split}_split.csv", index=False)

    print("Done")
    print("Output:", out_root)


if __name__ == "__main__":
    main()
