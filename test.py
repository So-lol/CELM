import os, glob, pickle

files = glob.glob(os.environ["CELM_DATA_ROOT"] + "/matched_eeg_recordings_report/S0002/*/processed_eeg/*/*.pkl")
print("pkl count:", len(files))
print(files[:3])

x = pickle.load(open(files[0], "rb"))
print(x.keys())
print(x["signal"].shape)
print(x["available_channels"])

from dataset.eeg_report_data_loader import get_harvard_data_loader

dl = get_harvard_data_loader(
    site="S0002",
    split="train",
    split_type="random_split_data_by_patient",
    task="eeg_llm_projection_only",
    load_eeg=True,
    batch_size=1,
    num_workers=0,
)

b = next(iter(dl))
print("metadata:", b["meta_data"][0])
print("eeg shape:", b["eeg_segments"][0][0].shape)
print("channels:", b["available_channels"][0][0])
print("prompt preview:", b["generated_prompt"][0][:500])
print("label preview:", b["labels"][0][:500])

import torch
p = "eeg_encoders/pretrained_checkpoints/cbramod_pretrained_weights.pth"
sd = torch.load(p, map_location="cpu")
print(type(sd))
print(len(sd))
print(list(sd.keys())[:5])

from configs.default_configs import HARVARD_DATASET_CONFIG
print(HARVARD_DATASET_CONFIG)

import yaml
from eeg_llm.eeg_llm import create_eeg_llm

import pandas as pd

p = "results/eeg_llm_projection_only/smoke_s0002/cbramod_Qwen3-4B-Instruct-2507/inference_results_S0002/checkpoint_epoch_9/overall_scores.csv"
df = pd.read_csv(p)
print(df[[
    "deidentified_name",
    "bertscore_precision",
    "bertscore_recall",
    "bertscore_f1",
    "rouge1",
    "meteor"
]])
print("\nmeans:")
print(df[["bleu-1", "rouge1", "meteor", "bertscore_f1"]].mean())