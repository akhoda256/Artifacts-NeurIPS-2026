import os
import time
import random
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Configuration
# ============================================================

CORE = 4
FREQUENCY_MHZ = 1800

REPEATS = 50
WARMUP = 10
SAFETY_FACTOR = 1.10

OUTPUT_RAW_CSV = "lass_benchmark_final_runtime_raw_1800mhz.csv"
OUTPUT_SUMMARY_CSV = "lass_benchmark_final_runtime_summary_1800mhz.csv"

OUTPUT_JOBTYPE_BOUNDS_CSV = "paper_table_jobtype_variability_1800mhz.csv"
OUTPUT_WITHIN_REQUEST_CSV = "paper_table_within_fixed_request_variability_1800mhz.csv"
OUTPUT_CONFIG_LEVEL_CSV = "paper_table_configuration_level_variability_1800mhz.csv"
OUTPUT_COMBINED_CSV = "paper_table_combined_variability_1800mhz.csv"

OUTPUT_DIR = "lass_benchmark_final_figures"

# Single-threaded numerical libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DEVICE = torch.device("cpu")


# ============================================================
# System helpers
# ============================================================

def run_sudo_command(cmd):
    result = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed:\n{cmd}\n\nstderr:\n{result.stderr}"
        )


def sudo_write_sysfs(path, value):
    run_sudo_command(f"echo {value} | sudo tee {path} > /dev/null")


def pin_to_core(core_id):
    os.sched_setaffinity(0, {core_id})
    print(f"Process pinned to CPU core {core_id}")
    print(f"Affinity: {sorted(os.sched_getaffinity(0))}")


def get_core_frequency(core_id):
    path = f"/sys/devices/system/cpu/cpu{core_id}/cpufreq/scaling_cur_freq"

    try:
        with open(path, "r") as f:
            return int(f.read().strip()) / 1000.0
    except Exception:
        return None


def set_core_frequency(core_id, freq_mhz):
    freq_khz = int(freq_mhz * 1000)
    base = f"/sys/devices/system/cpu/cpu{core_id}/cpufreq"

    governor_path = f"{base}/scaling_governor"
    available_governor_path = f"{base}/scaling_available_governors"
    min_path = f"{base}/scaling_min_freq"
    max_path = f"{base}/scaling_max_freq"
    cur_path = f"{base}/scaling_cur_freq"
    cpuinfo_min_path = f"{base}/cpuinfo_min_freq"
    cpuinfo_max_path = f"{base}/cpuinfo_max_freq"

    if not os.path.exists(base):
        raise RuntimeError(f"cpufreq directory does not exist: {base}")

    with open(cpuinfo_min_path, "r") as f:
        cpu_min = int(f.read().strip())

    with open(cpuinfo_max_path, "r") as f:
        cpu_max = int(f.read().strip())

    if freq_khz < cpu_min:
        print(f"Requested {freq_mhz} MHz below minimum. Using {cpu_min / 1000:.0f} MHz.")
        freq_khz = cpu_min

    if freq_khz > cpu_max:
        print(f"Requested {freq_mhz} MHz above maximum. Using {cpu_max / 1000:.0f} MHz.")
        freq_khz = cpu_max

    if os.path.exists(available_governor_path):
        with open(available_governor_path, "r") as f:
            governors = f.read().strip().split()

        if "userspace" in governors:
            governor = "userspace"
        elif "performance" in governors:
            governor = "performance"
        else:
            governor = governors[0]

        sudo_write_sysfs(governor_path, governor)
        print(f"CPU{core_id} governor set to {governor}")

    with open(min_path, "r") as f:
        cur_min = int(f.read().strip())

    with open(max_path, "r") as f:
        cur_max = int(f.read().strip())

    if freq_khz > cur_max:
        sudo_write_sysfs(max_path, freq_khz)
        sudo_write_sysfs(min_path, freq_khz)
    elif freq_khz < cur_min:
        sudo_write_sysfs(min_path, freq_khz)
        sudo_write_sysfs(max_path, freq_khz)
    else:
        sudo_write_sysfs(max_path, freq_khz)
        sudo_write_sysfs(min_path, freq_khz)

    time.sleep(1.0)

    with open(cur_path, "r") as f:
        actual_khz = int(f.read().strip())

    actual_mhz = actual_khz / 1000.0

    print(
        f"CPU{core_id}: requested={freq_khz / 1000:.0f} MHz, "
        f"actual={actual_mhz:.0f} MHz"
    )

    return actual_mhz


# ============================================================
# Workload 1: Lightweight object detection + variable NMS
# ============================================================

class ObjectDetectionNMS(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),

            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, image, boxes):
        y = self.backbone(image)

        x1 = boxes[:, 0:1]
        y1 = boxes[:, 1:2]
        x2 = boxes[:, 2:3]
        y2 = boxes[:, 3:4]

        xx1 = torch.maximum(x1, x1.T)
        yy1 = torch.maximum(y1, y1.T)
        xx2 = torch.minimum(x2, x2.T)
        yy2 = torch.minimum(y2, y2.T)

        inter_w = torch.clamp(xx2 - xx1, min=0.0)
        inter_h = torch.clamp(yy2 - yy1, min=0.0)
        inter = inter_w * inter_h

        area = torch.clamp(x2 - x1, min=0.0) * torch.clamp(y2 - y1, min=0.0)
        union = area + area.T - inter + 1e-6
        iou = inter / union

        scores = torch.softmax(iou.mean(dim=1), dim=0)

        return y.sum() + iou.sum() + scores.sum()


# ============================================================
# Workload 2: Multi-object tracking
# ============================================================

class MultiObjectTracking(nn.Module):
    def __init__(self, state_dim=16, embed_dim=256):
        super().__init__()

        self.embed = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )

        self.refine = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.update = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, state_dim),
        )

    def forward(self, tracks, detections):
        track_emb = self.embed(tracks)
        det_emb = self.embed(detections)

        assoc = track_emb @ det_emb.T
        weights = torch.softmax(assoc, dim=-1)
        matched = weights @ det_emb

        for _ in range(4):
            matched = self.refine(matched)
            assoc2 = matched @ det_emb.T
            weights2 = torch.softmax(assoc2, dim=-1)
            matched = weights2 @ det_emb

        updated = self.update(matched)

        return updated.sum()


# ============================================================
# Workload 3: Semantic segmentation
# ============================================================

class SemanticSegmentation(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 20, 1),
        )

    def forward(self, x, active_regions):
        y = self.encoder(x)
        y = self.decoder(y)

        acc = y.sum()

        for _ in range(active_regions):
            pooled = F.adaptive_avg_pool2d(y, (16, 16))
            refined = pooled @ pooled.transpose(-1, -2)
            acc = acc + refined.sum()

        return acc


# ============================================================
# Workload 4: LLM generation-style inference
# ============================================================

class TinyLLMGeneration(nn.Module):
    def __init__(
            self,
            vocab_size=8000,
            d_model=128,
            nhead=4,
            dim_feedforward=512,
            num_layers=4,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, output_tokens):
        x = self.embedding(input_ids)
        y = self.encoder(x)
        logits = self.head(y[:, -1, :])
        next_ids = torch.argmax(logits, dim=-1, keepdim=True)

        acc = logits.sum()

        for _ in range(output_tokens):
            x = self.embedding(next_ids)
            y = self.encoder(x)
            logits = self.head(y[:, -1, :])
            next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            acc = acc + logits.sum()

        return acc


# ============================================================
# Workload 5: Early-exit transformer
# ============================================================

class EarlyExitTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, dim_feedforward=512, max_layers=12):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=True,
            )
            for _ in range(max_layers)
        ])

        self.head = nn.Linear(d_model, 10)

    def forward(self, x, exit_layer):
        y = x

        for i in range(exit_layer):
            y = self.layers[i](y)

        return self.head(y[:, 0, :])


# ============================================================
# Workload 6: MoE MLP
# ============================================================

class MoEMLP(nn.Module):
    def __init__(
            self,
            input_dims=(128, 256, 512),
            hidden_dim=1024,
            output_dim=128,
            num_experts=8,
    ):
        super().__init__()

        self.input_dims = input_dims
        self.num_experts = num_experts

        self.experts_by_dim = nn.ModuleDict()

        for input_dim in input_dims:
            experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, output_dim),
                )
                for _ in range(num_experts)
            ])

            self.experts_by_dim[str(input_dim)] = experts

        self.final = nn.Linear(output_dim, 10)

    def forward(self, x, input_dim, active_experts):
        experts = self.experts_by_dim[str(input_dim)]
        active_experts = min(active_experts, self.num_experts)

        outputs = []

        for i in range(active_experts):
            outputs.append(experts[i](x))

        y = torch.stack(outputs, dim=0).mean(dim=0)

        return self.final(y)


# ============================================================
# Model construction
# ============================================================

def build_models():
    return {
        "object_detection_nms": ObjectDetectionNMS().to(DEVICE).eval(),
        "multi_object_tracking": MultiObjectTracking().to(DEVICE).eval(),
        "semantic_segmentation": SemanticSegmentation().to(DEVICE).eval(),
        "llm_generation": TinyLLMGeneration().to(DEVICE).eval(),
        "early_exit_transformer": EarlyExitTransformer().to(DEVICE).eval(),
        "moe_mlp": MoEMLP().to(DEVICE).eval(),
    }


# ============================================================
# Input generation and execution
# ============================================================

def make_boxes(num_boxes):
    boxes = torch.rand(num_boxes, 4, device=DEVICE)
    x1y1 = torch.minimum(boxes[:, 0:2], boxes[:, 2:4])
    x2y2 = torch.maximum(boxes[:, 0:2], boxes[:, 2:4])
    return torch.cat([x1y1, x2y2], dim=1)


def make_input(job_type, batch_size, primary_value, secondary_value):
    if job_type == "object_detection_nms":
        image_size = primary_value
        num_boxes = secondary_value
        image = torch.randn(batch_size, 3, image_size, image_size, device=DEVICE)
        boxes = make_boxes(num_boxes)
        return image, boxes

    if job_type == "multi_object_tracking":
        num_tracks = primary_value
        num_detections = secondary_value
        tracks = torch.randn(num_tracks, 16, device=DEVICE)
        detections = torch.randn(num_detections, 16, device=DEVICE)
        return tracks, detections

    if job_type == "semantic_segmentation":
        image_size = primary_value
        image = torch.randn(batch_size, 3, image_size, image_size, device=DEVICE)
        return image

    if job_type == "llm_generation":
        input_tokens = primary_value
        input_ids = torch.randint(
            low=0,
            high=8000,
            size=(batch_size, input_tokens),
            device=DEVICE,
        )
        return input_ids

    if job_type == "early_exit_transformer":
        sequence_length = primary_value
        x = torch.randn(batch_size, sequence_length, 128, device=DEVICE)
        return x

    if job_type == "moe_mlp":
        input_dim = primary_value
        x = torch.randn(batch_size, input_dim, device=DEVICE)
        return x, input_dim

    raise ValueError(f"Unknown job type: {job_type}")


def run_job(model, job_type, x, secondary_value):
    if job_type == "object_detection_nms":
        image, boxes = x
        return model(image, boxes)

    if job_type == "multi_object_tracking":
        tracks, detections = x
        return model(tracks, detections)

    if job_type == "semantic_segmentation":
        active_regions = secondary_value
        return model(x, active_regions)

    if job_type == "llm_generation":
        output_tokens = secondary_value
        return model(x, output_tokens)

    if job_type == "early_exit_transformer":
        exit_layer = secondary_value
        return model(x, exit_layer)

    if job_type == "moe_mlp":
        active_experts = secondary_value
        x_tensor, input_dim = x
        return model(x_tensor, input_dim, active_experts)

    raise ValueError(f"Unknown job type: {job_type}")


# ============================================================
# Benchmark grid
# ============================================================

def build_experiment_grid():
    return {
        "object_detection_nms": {
            "group": "autonomous_perception",
            "variability_source": "candidate_boxes",
            "batch_sizes": [1],
            "primary_feature_name": "image_size",
            "primary_feature_values": [224, 320],
            "secondary_feature_name": "num_boxes",
            "secondary_feature_values": [50, 100, 200, 400, 800, 1200],
        },

        "multi_object_tracking": {
            "group": "autonomous_perception",
            "variability_source": "tracks_and_detections",
            "batch_sizes": [1],
            "primary_feature_name": "num_tracks",
            "primary_feature_values": [64, 128, 256, 512],
            "secondary_feature_name": "num_detections",
            "secondary_feature_values": [64, 128, 256, 512],
        },

        "semantic_segmentation": {
            "group": "autonomous_perception",
            "variability_source": "active_regions",
            "batch_sizes": [1],
            "primary_feature_name": "image_size",
            "primary_feature_values": [160, 224, 288, 320, 360],
            "secondary_feature_name": "active_regions",
            "secondary_feature_values": [1, 4, 8, 16, 32],
        },

        "llm_generation": {
            "group": "ml_service",
            "variability_source": "output_tokens",
            "batch_sizes": [1],
            "primary_feature_name": "input_tokens",
            "primary_feature_values": [32, 64, 128],
            "secondary_feature_name": "output_tokens",
            "secondary_feature_values": [1, 4, 16, 64, 128],
        },

        "early_exit_transformer": {
            "group": "ml_service",
            "variability_source": "exit_layer",
            "batch_sizes": [1],
            "primary_feature_name": "sequence_length",
            "primary_feature_values": [64, 128, 256],
            "secondary_feature_name": "exit_layer",
            "secondary_feature_values": [1, 2, 4, 8, 12],
        },

        "moe_mlp": {
            "group": "ml_service",
            "variability_source": "active_experts",
            "batch_sizes": [1],
            "primary_feature_name": "input_dim",
            "primary_feature_values": [128, 256, 512],
            "secondary_feature_name": "active_experts",
            "secondary_feature_values": [1, 2, 4, 8],
        },
    }


# ============================================================
# Measurement
# ============================================================

def measure_runtime(
        models,
        job_type,
        batch_size,
        primary_value,
        secondary_value,
        repeats,
        warmup,
):
    model = models[job_type]
    x = make_input(job_type, batch_size, primary_value, secondary_value)

    with torch.no_grad():
        for _ in range(warmup):
            y = run_job(model, job_type, x, secondary_value)
            if isinstance(y, torch.Tensor):
                _ = y.sum().item()

    rows = []

    with torch.no_grad():
        for rep in range(repeats):
            actual_freq_start = get_core_frequency(CORE)

            start_ns = time.perf_counter_ns()

            y = run_job(model, job_type, x, secondary_value)

            if isinstance(y, torch.Tensor):
                _ = y.sum().item()

            end_ns = time.perf_counter_ns()

            actual_freq_end = get_core_frequency(CORE)

            runtime_sec = (end_ns - start_ns) / 1e9

            rows.append({
                "repetition": rep,
                "runtime_sec": runtime_sec,
                "runtime_ms": runtime_sec * 1000.0,
                "actual_freq_start_mhz": actual_freq_start,
                "actual_freq_end_mhz": actual_freq_end,
            })

    return rows


# ============================================================
# Summary tables for paper
# ============================================================

def summarize_raw(raw_df):
    group_cols = [
        "benchmark_group",
        "job_type",
        "variability_source",
        "batch_size",
        "primary_feature_name",
        "primary_feature_value",
        "secondary_feature_name",
        "secondary_feature_value",
    ]

    rows = []

    for key, group in raw_df.groupby(group_cols):
        times = group["runtime_sec"].values.astype(float)

        (
            benchmark_group,
            job_type,
            variability_source,
            batch_size,
            primary_feature_name,
            primary_feature_value,
            secondary_feature_name,
            secondary_feature_value,
        ) = key

        rows.append({
            "benchmark_group": benchmark_group,
            "job_type": job_type,
            "variability_source": variability_source,
            "batch_size": batch_size,
            "primary_feature_name": primary_feature_name,
            "primary_feature_value": primary_feature_value,
            "secondary_feature_name": secondary_feature_name,
            "secondary_feature_value": secondary_feature_value,
            "count": len(times),
            "mean_time_sec": float(np.mean(times)),
            "std_time_sec": float(np.std(times)),
            "min_time_sec": float(np.min(times)),
            "p50_time_sec": float(np.percentile(times, 50)),
            "p90_time_sec": float(np.percentile(times, 90)),
            "p99_time_sec": float(np.percentile(times, 99)),
            "max_time_sec": float(np.max(times)),
            "mean_time_ms": float(np.mean(times) * 1000.0),
            "p50_time_ms": float(np.percentile(times, 50) * 1000.0),
            "p90_time_ms": float(np.percentile(times, 90) * 1000.0),
            "p99_time_ms": float(np.percentile(times, 99) * 1000.0),
        })

    return pd.DataFrame(rows)


def compute_jobtype_variability(summary_df, safety_factor):
    rows = []

    for job_type, group in summary_df.groupby("job_type"):
        benchmark_group = group["benchmark_group"].iloc[0]
        variability_source = group["variability_source"].iloc[0]

        bcet = float(group["min_time_sec"].min())
        wcet = float(group["max_time_sec"].max() * safety_factor)
        rho = wcet / bcet

        rows.append({
            "benchmark_group": benchmark_group,
            "job_type": job_type,
            "variability_source": variability_source,
            "bound_granularity": "job_type",
            "bcet_sec": bcet,
            "wcet_sec": wcet,
            "rho": rho,
            "safety_factor": safety_factor,
        })

    return pd.DataFrame(rows)


def compute_within_fixed_request_variability(summary_df, safety_factor):
    group_cols = [
        "benchmark_group",
        "job_type",
        "variability_source",
        "batch_size",
        "primary_feature_name",
        "primary_feature_value",
        "secondary_feature_name",
    ]

    rows = []

    for key, group in summary_df.groupby(group_cols):
        (
            benchmark_group,
            job_type,
            variability_source,
            batch_size,
            primary_feature_name,
            primary_feature_value,
            secondary_feature_name,
        ) = key

        bcet = float(group["min_time_sec"].min())
        wcet = float(group["max_time_sec"].max() * safety_factor)
        rho = wcet / bcet

        rows.append({
            "benchmark_group": benchmark_group,
            "job_type": job_type,
            "variability_source": variability_source,
            "bound_granularity": "within_fixed_request",
            "batch_size": batch_size,
            "fixed_feature": primary_feature_name,
            "fixed_feature_value": primary_feature_value,
            "varied_feature": secondary_feature_name,
            "bcet_sec": bcet,
            "wcet_sec": wcet,
            "rho": rho,
            "safety_factor": safety_factor,
        })

    df = pd.DataFrame(rows)

    paper_rows = []
    for job_type, group in df.groupby("job_type"):
        idx = group["rho"].idxmax()
        max_row = group.loc[idx]

        paper_rows.append({
            "benchmark_group": max_row["benchmark_group"],
            "job_type": job_type,
            "variability_source": max_row["variability_source"],
            "bound_granularity": "within_fixed_request_max",
            "fixed_feature": max_row["fixed_feature"],
            "fixed_feature_value": max_row["fixed_feature_value"],
            "varied_feature": max_row["varied_feature"],
            "bcet_sec": max_row["bcet_sec"],
            "wcet_sec": max_row["wcet_sec"],
            "rho": max_row["rho"],
            "safety_factor": safety_factor,
        })

    return df, pd.DataFrame(paper_rows)


def compute_configuration_level_variability(raw_df, safety_factor):
    group_cols = [
        "benchmark_group",
        "job_type",
        "variability_source",
        "batch_size",
        "primary_feature_name",
        "primary_feature_value",
        "secondary_feature_name",
        "secondary_feature_value",
    ]

    rows = []

    for key, group in raw_df.groupby(group_cols):
        (
            benchmark_group,
            job_type,
            variability_source,
            batch_size,
            primary_feature_name,
            primary_feature_value,
            secondary_feature_name,
            secondary_feature_value,
        ) = key

        values = group["runtime_sec"].values.astype(float)

        bcet = float(np.min(values))
        wcet = float(np.max(values) * safety_factor)
        rho = wcet / bcet

        rows.append({
            "benchmark_group": benchmark_group,
            "job_type": job_type,
            "variability_source": variability_source,
            "bound_granularity": "configuration",
            "batch_size": batch_size,
            "primary_feature_name": primary_feature_name,
            "primary_feature_value": primary_feature_value,
            "secondary_feature_name": secondary_feature_name,
            "secondary_feature_value": secondary_feature_value,
            "bcet_sec": bcet,
            "wcet_sec": wcet,
            "rho": rho,
            "safety_factor": safety_factor,
        })

    df = pd.DataFrame(rows)

    paper_rows = []
    for job_type, group in df.groupby("job_type"):
        paper_rows.append({
            "benchmark_group": group["benchmark_group"].iloc[0],
            "job_type": job_type,
            "variability_source": group["variability_source"].iloc[0],
            "bound_granularity": "configuration_level_mean",
            "bcet_sec": float(group["bcet_sec"].mean()),
            "wcet_sec": float(group["wcet_sec"].mean()),
            "rho": float(group["rho"].mean()),
            "rho_max": float(group["rho"].max()),
            "safety_factor": safety_factor,
        })

    return df, pd.DataFrame(paper_rows)


def make_combined_paper_table(jobtype_df, within_paper_df, config_paper_df):
    rows = []

    for _, row in jobtype_df.iterrows():
        job_type = row["job_type"]

        within = within_paper_df[within_paper_df["job_type"] == job_type]
        config = config_paper_df[config_paper_df["job_type"] == job_type]

        rows.append({
            "benchmark_group": row["benchmark_group"],
            "job_type": job_type,
            "variability_source": row["variability_source"],
            "job_type_rho": float(row["rho"]),
            "within_fixed_request_rho_max": float(within["rho"].iloc[0]) if len(within) else np.nan,
            "configuration_level_rho_mean": float(config["rho"].iloc[0]) if len(config) else np.nan,
            "configuration_level_rho_max": float(config["rho_max"].iloc[0]) if len(config) else np.nan,
            "job_type_bcet_ms": float(row["bcet_sec"] * 1000.0),
            "job_type_wcet_ms": float(row["wcet_sec"] * 1000.0),
        })

    return pd.DataFrame(rows)


# ============================================================
# Plots
# ============================================================

def plot_runtime_curves(summary_df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for job_type in sorted(summary_df["job_type"].unique()):
        sub_job = summary_df[summary_df["job_type"] == job_type]

        primary_name = sub_job["primary_feature_name"].iloc[0]
        secondary_name = sub_job["secondary_feature_name"].iloc[0]

        for primary_value in sorted(sub_job["primary_feature_value"].unique()):
            sub = sub_job[sub_job["primary_feature_value"] == primary_value]

            plt.figure(figsize=(7, 5))

            for batch_size in sorted(sub["batch_size"].unique()):
                b = sub[sub["batch_size"] == batch_size].sort_values(
                    "secondary_feature_value"
                )

                plt.plot(
                    b["secondary_feature_value"],
                    b["mean_time_ms"],
                    marker="o",
                    label=f"batch={batch_size}",
                )

            plt.xlabel(secondary_name)
            plt.ylabel("Mean execution time (ms)")
            plt.title(f"{job_type}: {primary_name}={primary_value}")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()

            filename = (
                f"{OUTPUT_DIR}/"
                f"{job_type}_{primary_name}_{primary_value}_vs_{secondary_name}.png"
            )

            plt.savefig(filename, dpi=200)
            plt.close()


def plot_variability_tables(combined_df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    labels = combined_df["job_type"]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, combined_df["job_type_rho"])
    plt.ylabel(r"Job-type variability $\rho$")
    plt.title("Job-Type Execution-Time Variability")
    plt.xticks(rotation=30, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/job_type_rho.png", dpi=200)
    plt.close()

    x = np.arange(len(combined_df))
    width = 0.25

    plt.figure(figsize=(11, 5))
    plt.bar(x - width, combined_df["job_type_rho"], width=width, label="job-type")
    plt.bar(x, combined_df["within_fixed_request_rho_max"], width=width, label="within-fixed-request")
    plt.bar(x + width, combined_df["configuration_level_rho_mean"], width=width, label="configuration-level mean")

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel(r"Execution-time variability $\rho$")
    plt.title("Variability Under Different Bound Granularities")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/rho_granularity_comparison.png", dpi=200)
    plt.close()

    for group_name in sorted(combined_df["benchmark_group"].unique()):
        sub = combined_df[combined_df["benchmark_group"] == group_name]

        plt.figure(figsize=(8, 5))
        plt.bar(sub["job_type"], sub["job_type_rho"])
        plt.ylabel(r"Job-type variability $\rho$")
        plt.title(f"Job-Type Variability: {group_name}")
        plt.xticks(rotation=30, ha="right")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/job_type_rho_{group_name}.png", dpi=200)
        plt.close()


# ============================================================
# Main
# ============================================================

def main():
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)

    pin_to_core(CORE)
    actual_freq = set_core_frequency(CORE, FREQUENCY_MHZ)

    models = build_models()
    grid = build_experiment_grid()

    raw_rows = []

    for job_type, cfg in grid.items():
        benchmark_group = cfg["group"]
        variability_source = cfg["variability_source"]
        primary_name = cfg["primary_feature_name"]
        secondary_name = cfg["secondary_feature_name"]

        for batch_size in cfg["batch_sizes"]:
            for primary_value in cfg["primary_feature_values"]:
                for secondary_value in cfg["secondary_feature_values"]:
                    print("\n================================================")
                    print(
                        f"group={benchmark_group}, "
                        f"job={job_type}, "
                        f"batch={batch_size}, "
                        f"{primary_name}={primary_value}, "
                        f"{secondary_name}={secondary_value}"
                    )
                    print("================================================")

                    rows = measure_runtime(
                        models=models,
                        job_type=job_type,
                        batch_size=batch_size,
                        primary_value=primary_value,
                        secondary_value=secondary_value,
                        repeats=REPEATS,
                        warmup=WARMUP,
                    )

                    times = np.array([r["runtime_sec"] for r in rows])

                    for r in rows:
                        raw_rows.append({
                            "core": CORE,
                            "requested_freq_mhz": FREQUENCY_MHZ,
                            "actual_freq_mhz": actual_freq,
                            "benchmark_group": benchmark_group,
                            "job_type": job_type,
                            "variability_source": variability_source,
                            "batch_size": batch_size,
                            "primary_feature_name": primary_name,
                            "primary_feature_value": primary_value,
                            "secondary_feature_name": secondary_name,
                            "secondary_feature_value": secondary_value,
                            "repetition": r["repetition"],
                            "runtime_sec": r["runtime_sec"],
                            "runtime_ms": r["runtime_ms"],
                            "actual_freq_start_mhz": r["actual_freq_start_mhz"],
                            "actual_freq_end_mhz": r["actual_freq_end_mhz"],
                        })

                    pd.DataFrame(raw_rows).to_csv(OUTPUT_RAW_CSV, index=False)

                    print(
                        f"mean={np.mean(times) * 1000.0:.4f} ms, "
                        f"p50={np.percentile(times, 50) * 1000.0:.4f} ms, "
                        f"p99={np.percentile(times, 99) * 1000.0:.4f} ms"
                    )

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(OUTPUT_RAW_CSV, index=False)

    summary_df = summarize_raw(raw_df)
    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    jobtype_df = compute_jobtype_variability(summary_df, SAFETY_FACTOR)
    jobtype_df.to_csv(OUTPUT_JOBTYPE_BOUNDS_CSV, index=False)

    within_all_df, within_paper_df = compute_within_fixed_request_variability(
        summary_df,
        SAFETY_FACTOR,
    )
    within_all_df.to_csv("all_within_fixed_request_variability_1800mhz.csv", index=False)
    within_paper_df.to_csv(OUTPUT_WITHIN_REQUEST_CSV, index=False)

    config_all_df, config_paper_df = compute_configuration_level_variability(
        raw_df,
        SAFETY_FACTOR,
    )
    config_all_df.to_csv("all_configuration_level_variability_1800mhz.csv", index=False)
    config_paper_df.to_csv(OUTPUT_CONFIG_LEVEL_CSV, index=False)

    combined_df = make_combined_paper_table(
        jobtype_df,
        within_paper_df,
        config_paper_df,
    )
    combined_df.to_csv(OUTPUT_COMBINED_CSV, index=False)

    plot_runtime_curves(summary_df)
    plot_variability_tables(combined_df)

    print("\nSaved raw and summary data:")
    print(f"- {OUTPUT_RAW_CSV}")
    print(f"- {OUTPUT_SUMMARY_CSV}")

    print("\nSaved paper tables:")
    print(f"- {OUTPUT_JOBTYPE_BOUNDS_CSV}")
    print(f"- {OUTPUT_WITHIN_REQUEST_CSV}")
    print(f"- {OUTPUT_CONFIG_LEVEL_CSV}")
    print(f"- {OUTPUT_COMBINED_CSV}")

    print("\nSaved detailed ablation tables:")
    print("- all_within_fixed_request_variability_1800mhz.csv")
    print("- all_configuration_level_variability_1800mhz.csv")

    print("\nSaved figures:")
    print(f"- {OUTPUT_DIR}/job_type_rho.png")
    print(f"- {OUTPUT_DIR}/rho_granularity_comparison.png")
    print(f"- {OUTPUT_DIR}/job_type_rho_autonomous_perception.png")
    print(f"- {OUTPUT_DIR}/job_type_rho_ml_service.png")
    print(f"- {OUTPUT_DIR}/<job>_<primary_feature>_<value>_vs_<secondary_feature>.png")

    print("\nCombined paper table:")
    print(combined_df)


if __name__ == "__main__":
    main()