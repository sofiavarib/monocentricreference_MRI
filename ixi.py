from functools import partial
from pathlib import Path
import copy
import random
import re

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------
# 1. Configuration & Setup
# ---------------------------------------------------------------------

BASE_DIR = Path(".")
IXI_DIR = BASE_DIR / "IXI"
IXI_T1_DIR = IXI_DIR
IXI_XLS_PATH = BASE_DIR / "IXI.xls"
OUTPUT_DIR = BASE_DIR / "medicalnet_ixi_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRETRAIN_PATH = "./resnet_10.pth"
MODEL_DEPTH = 10
FREEZE_THROUGH_LAYER3 = True
LAYER4_LR = 1e-4
FC_LR = 1e-3
WARMUP_EPOCHS = 10

TARGET_SHAPE = (128, 128, 128)
TASK = "sex"  # "sex" (SEX_ID: 1=Male -> 0, 2=Female -> 1) or "older_than_50" (AGE > 50)
RANDOM_SEED = 42
MIN_TEST_SAMPLES = 20
BATCH_SIZE = 8
NUM_EPOCHS = 200
PATIENCE = 20
WEIGHT_DECAY = 5e-2
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# 2. IXI Metadata & NIfTI Matching (3 Sites: Guys, HH, IOP)
# ---------------------------------------------------------------------

def _parse_site_from_name(filename: str) -> str:
    match = re.search(r"IXI\d+-([A-Za-z]+)-", filename, flags=re.IGNORECASE)
    if not match:
        return "Unknown"
    raw = match.group(1).upper()
    if raw.startswith("GUY"):
        return "Guys"
    if raw == "HH":
        return "HH"
    if raw == "IOP":
        return "IOP"
    return raw


def _parse_subj_id(filename: str) -> str:
    match = re.search(r"(IXI\d+)", filename, flags=re.IGNORECASE)
    return match.group(1).upper() if match else filename


def load_ixi_participants(t1_dir: Path, xls_path: Path, task: str = TASK) -> pd.DataFrame:
    print("Loading IXI metadata and matching T1 NIfTI files...")
    if xls_path.suffix.lower() in (".xls", ".xlsx"):
        sheets = pd.read_excel(xls_path, sheet_name=None)
        meta = next(
            (df for df in sheets.values() if any(str(c).strip().upper() == "IXI_ID" for c in df.columns)),
            next(iter(sheets.values())),
        )
    else:
        meta = pd.read_csv(xls_path)

    meta.columns = [str(c).strip().upper() for c in meta.columns]
    print(f"Spreadsheet columns: {list(meta.columns)}")

    id_col = next(c for c in ["IXI_ID", "SUBJECT_ID", "ID"] if c in meta.columns)
    meta["IXI_NUM"] = (
        meta[id_col]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
        .pipe(pd.to_numeric, errors="coerce")
    )
    meta = meta.dropna(subset=["IXI_NUM"]).copy()
    meta["Subject"] = meta["IXI_NUM"].astype(int).map(lambda n: f"IXI{n:03d}")

    nifti_files = sorted(list(t1_dir.rglob("*.nii")) + list(t1_dir.rglob("*.nii.gz")))
    if not nifti_files and t1_dir.parent.exists():
        print(f"No NIfTI files in {t1_dir}; searching {t1_dir.parent}...")
        nifti_files = sorted(list(t1_dir.parent.rglob("IXI*-T1.nii*")))

    by_subj = {}
    for p in nifti_files:
        if p.is_file() and p.stat().st_size > 0:
            by_subj.setdefault(_parse_subj_id(p.name), []).append(p)

    print(f"Found {len(nifti_files)} NIfTI files across {len(by_subj)} unique IXI subjects.")
    print(f"Valid spreadsheet rows: {len(meta)} (example IDs: {meta['Subject'].head(3).tolist()})")

    records = []
    for _, row in meta.iterrows():
        subj = row["Subject"]
        paths = by_subj.get(subj, [])
        if not paths:
            continue

        img_path = paths[0]
        site = _parse_site_from_name(img_path.name)

        if task == "sex":
            sex_col = next(
                (c for c in meta.columns if c.startswith("SEX_ID") or c == "SEX"),
                None,
            )
            if sex_col is None:
                raise KeyError(f"Could not find a SEX column in {list(meta.columns)}")

            raw_sex = str(row[sex_col]).strip().upper()
            if raw_sex in ("1", "1.0", "M", "MALE"):
                label = 0
            elif raw_sex in ("2", "2.0", "F", "FEMALE"):
                label = 1
            else:
                continue
        elif task == "older_than_50":
            age_col = next((c for c in ["AGE", "AGE_AT_SCAN"] if c in meta.columns), None)
            if age_col is None:
                raise KeyError(f"Could not find an AGE column in {list(meta.columns)}")

            age_val = pd.to_numeric(row[age_col], errors="coerce")
            if pd.isna(age_val):
                continue
            label = int(age_val > 50.0)
        else:
            raise ValueError(f"Unsupported task: {task}")

        records.append({
            "Subject": subj,
            "Site": site,
            "image_path": str(img_path),
            "label": label,
        })

    participants = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["Subject"], keep="first")
        .reset_index(drop=True)
    )
    if participants.empty:
        raise RuntimeError(
            f"Matched 0 subjects (NIfTIs={len(by_subj)}, Excel rows={len(meta)}). "
            f"Sample NIfTI IDs={list(by_subj.keys())[:5]}"
        )

    print("\nIXI Dataset Summary by Site:")
    print(pd.crosstab(participants["Site"], participants["label"], margins=True))
    return participants


# ---------------------------------------------------------------------
# 3. Volume Loading, Resizing & Intensity Normalization
# ---------------------------------------------------------------------

PERCENTILES = np.array([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99], dtype=np.float32)


def load_and_resize_volume(path, target_shape=TARGET_SHAPE):
    volume = nib.load(str(path)).get_fdata(dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)

    if volume.shape != target_shape:
        tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)
        tensor = F.interpolate(tensor, size=target_shape, mode="trilinear", align_corners=False)
        volume = tensor.squeeze(0).squeeze(0).numpy()

    return volume.astype(np.float32)


def train_nyul_landmarks(image_paths):
    all_landmarks = []
    for path in image_paths:
        try:
            vol = load_and_resize_volume(path)
            vals = vol[np.isfinite(vol) & (vol > 1e-8)]
            if len(vals) > 0:
                all_landmarks.append(np.percentile(vals, PERCENTILES))
        except Exception:
            continue
    if not all_landmarks:
        return PERCENTILES, np.zeros_like(PERCENTILES)
    return PERCENTILES, np.mean(all_landmarks, axis=0)


def fit_global_minmax(image_paths, target_shape=TARGET_SHAPE, only_nonzero=True):
    global_min = float("inf")
    global_max = -float("inf")

    for path in image_paths:
        try:
            vol = load_and_resize_volume(path, target_shape=target_shape)
        except Exception:
            continue
        finite_mask = np.isfinite(vol)
        mask = finite_mask & (vol > 1e-8) if only_nonzero else finite_mask
        vals = vol[mask]
        if vals.size > 0:
            global_min = min(global_min, float(vals.min()))
            global_max = max(global_max, float(vals.max()))

    if not np.isfinite(global_min) or not np.isfinite(global_max):
        return 0.0, 1.0
    return float(global_min), float(global_max)


def fit_global_zscore(image_paths, target_shape=TARGET_SHAPE, only_nonzero=True, eps=1e-6):
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0

    for path in image_paths:
        try:
            vol = load_and_resize_volume(path, target_shape=target_shape).astype(np.float64)
        except Exception:
            continue
        finite_mask = np.isfinite(vol)
        mask = finite_mask & (vol > 1e-8) if only_nonzero else finite_mask
        vals = vol[mask]
        if vals.size > 0:
            total_sum += float(vals.sum())
            total_sq_sum += float(np.dot(vals, vals))
            total_count += int(vals.size)

    if total_count == 0:
        return 0.0, 1.0
    mean = total_sum / total_count
    var = max(0.0, (total_sq_sum / total_count) - (mean * mean))
    std = float(np.sqrt(var))
    return float(mean), (std if std > eps else 1.0)


def apply_normalization(volume, mode, nyul_params=None, minmax_stats=None, zscore_stats=None):
    mask = np.isfinite(volume) & (volume > 1e-8)
    if not mask.any():
        return np.zeros_like(volume, dtype=np.float32)

    vals = volume[mask]
    out_vol = np.zeros_like(volume, dtype=np.float32)

    if mode in ["nyul_all", "nyul_max_site"]:
        src_pct, tgt_lm = nyul_params
        img_landmarks = np.percentile(vals, src_pct)
        norm_vals = np.interp(vals, img_landmarks, tgt_lm, left=tgt_lm[0], right=tgt_lm[-1])
        denom = tgt_lm[-1] if abs(tgt_lm[-1]) > 1e-6 else 1.0
        out_vol[mask] = norm_vals / denom

    elif mode == "global_minmax":
        v_min, v_max = minmax_stats
        denom = v_max - v_min
        out_vol[mask] = np.clip((vals - v_min) / denom, 0.0, 1.0) if denom > 1e-6 else 0.0

    elif mode == "global_zscore":
        mean, std = zscore_stats
        out_vol[mask] = np.clip((vals - mean) / std, -3.0, 3.0) if std > 1e-6 else 0.0

    else:
        raise ValueError(f"Unsupported normalization mode: {mode}")

    return out_vol


# ---------------------------------------------------------------------
# 4. Dataset & MedicalNet 3D ResNet Architecture
# ---------------------------------------------------------------------

class IXIDataset(Dataset):
    def __init__(self, dataframe, mode, nyul_params=None, minmax_stats=None, zscore_stats=None):
        self.frame = dataframe.reset_index(drop=True)
        self.mode = mode
        self.nyul_params = nyul_params
        self.minmax_stats = minmax_stats
        self.zscore_stats = zscore_stats

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        volume = load_and_resize_volume(row["image_path"])
        volume = apply_normalization(
            volume,
            self.mode,
            nyul_params=self.nyul_params,
            minmax_stats=self.minmax_stats,
            zscore_stats=self.zscore_stats,
        )
        x = torch.from_numpy(volume).unsqueeze(0).float()
        y = torch.tensor(row["label"], dtype=torch.float32)
        return x, y


def conv3x3x3(in_planes, out_planes, stride=1, dilation=1):
    return nn.Conv3d(
        in_planes, out_planes, kernel_size=3,
        stride=stride, padding=dilation, dilation=dilation, bias=False
    )


def downsample_basic_block(x, planes, stride, no_cuda=False):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.zeros(
        out.size(0), planes - out.size(1), out.size(2), out.size(3), out.size(4),
        device=out.device, dtype=out.dtype
    )
    return torch.cat([out, zero_pads], dim=1)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride=stride, dilation=dilation)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes, dilation=dilation)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class MedicalNetResNet(nn.Module):
    def __init__(self, block, layers, shortcut_type="B", num_classes=1, dropout_p=0.5):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], shortcut_type, stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], shortcut_type, stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], shortcut_type, stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], shortcut_type, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if shortcut_type == "A":
                downsample = partial(downsample_basic_block, planes=planes * block.expansion, stride=stride)
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm3d(planes * block.expansion),
                )
        layers = [block(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(self.dropout(x))


def get_medicalnet_resnet(depth=10, num_classes=1, pretrain_path=None, freeze_through_layer3=True, dropout_p=0.5):
    if depth == 10:
        model = MedicalNetResNet(BasicBlock, [1, 1, 1, 1], shortcut_type="B", num_classes=num_classes, dropout_p=dropout_p)
    elif depth == 18:
        model = MedicalNetResNet(BasicBlock, [2, 2, 2, 2], shortcut_type="A", num_classes=num_classes, dropout_p=dropout_p)
    else:
        raise ValueError("Supported depths are 10 or 18.")

    if pretrain_path and Path(pretrain_path).exists():
        checkpoint = torch.load(pretrain_path, map_location="cpu")
        pretrain_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in pretrain_dict.items()}
        model_dict = model.state_dict()
        matched = {k: v for k, v in cleaned.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(matched)
        model.load_state_dict(model_dict, strict=False)
        print(f"Loaded pretrained tensors: {len(matched)} / {len(model_dict)} ({100.0 * len(matched) / len(model_dict):.2f}% params)")

    if freeze_through_layer3:
        for module in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
            for param in module.parameters():
                param.requires_grad = False

    return model


def set_train_mode_with_frozen_eval(model, freeze_through_layer3=True):
    model.train()
    if freeze_through_layer3:
        for module in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
            module.eval()


# ---------------------------------------------------------------------
# 5. Metrics & Leave-One-Site-Out Runner
# ---------------------------------------------------------------------

def calculate_metrics(y_true, y_probs, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_probs = np.asarray(y_probs).astype(float)
    y_preds = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_preds, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_preds),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_preds),
        "Sensitivity": recall_score(y_true, y_preds, pos_label=1, zero_division=0),
        "Specificity": recall_score(y_true, y_preds, pos_label=0, zero_division=0),
        "Precision": precision_score(y_true, y_preds, pos_label=1, zero_division=0),
        "F1_Score": f1_score(y_true, y_preds, pos_label=1, zero_division=0),
        "AUC": roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) == 2 else np.nan,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def run_training_fold(tr_df, val_df, test_df, mode, nyul_params=None, minmax_stats=None, zscore_stats=None):
    train_loader = DataLoader(
        IXIDataset(tr_df, mode, nyul_params=nyul_params, minmax_stats=minmax_stats, zscore_stats=zscore_stats),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, drop_last=True,
    )
    val_loader = DataLoader(
        IXIDataset(val_df, mode, nyul_params=nyul_params, minmax_stats=minmax_stats, zscore_stats=zscore_stats),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        IXIDataset(test_df, mode, nyul_params=nyul_params, minmax_stats=minmax_stats, zscore_stats=zscore_stats),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
    )

    train_labels = tr_df["label"].values
    dampened_weight = np.sqrt(np.sum(train_labels == 0) / max(1, np.sum(train_labels == 1)))
    pos_weight_val = torch.tensor([dampened_weight], dtype=torch.float32).to(DEVICE)

    model = get_medicalnet_resnet(
        depth=MODEL_DEPTH,
        num_classes=1,
        pretrain_path=PRETRAIN_PATH,
        freeze_through_layer3=FREEZE_THROUGH_LAYER3,
        dropout_p=0.5,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")], "lr": LAYER4_LR},
        {"params": [p for p in model.fc.parameters() if p.requires_grad], "lr": FC_LR},
    ], weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)

    best_val_loss = float("inf")
    best_epoch = None
    best_state = None
    patience_cnt = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        set_train_mode_with_frozen_eval(model, freeze_through_layer3=FREEZE_THROUGH_LAYER3)
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(tr_df)

        model.eval()
        val_loss = 0.0
        val_preds, val_true, val_probs = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
                logits = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                probs = torch.sigmoid(logits).cpu().numpy().ravel()
                val_preds.extend((probs >= 0.5).astype(int))
                val_true.extend(y.cpu().numpy().astype(int))
                val_probs.extend(probs)

        val_loss /= len(val_df)
        val_probs = np.asarray(val_probs).ravel()
        val_true = np.asarray(val_true).ravel()
        val_bal_acc = balanced_accuracy_score(val_true, val_preds)
        val_auc = roc_auc_score(val_true, val_probs) if len(np.unique(val_true)) == 2 else 0.5

        print(
            f"  Epoch {epoch:02d}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | Val Bal Acc: {val_bal_acc:.4f}"
        )

        if epoch >= WARMUP_EPOCHS:
            if val_loss < (best_val_loss - 1e-4):
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_cnt = 0
            else:
                patience_cnt += 1

        if patience_cnt >= PATIENCE:
            print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, best val loss: {best_val_loss:.4f}).")
            break

    if best_state is not None:
        print(f"  Restoring checkpoint from epoch {best_epoch} with lowest val loss: {best_val_loss:.4f}")
        model.load_state_dict(best_state)

    model.eval()
    y_true, y_probs = [], []
    with torch.no_grad():
        for x, y in test_loader:
            probs = torch.sigmoid(model(x.to(DEVICE))).cpu().numpy().ravel()
            y_true.extend(y.numpy().astype(int))
            y_probs.extend(probs)

    return calculate_metrics(y_true, y_probs, threshold=0.5)


def print_paired_comparisons(results_df: pd.DataFrame, ref_mode: str = "nyul_max_site"):
    pivoted = results_df.pivot(index="Test_Site", columns="Mode", values="AUC")
    if ref_mode not in pivoted.columns:
        return
    print(f"\n=== Paired Fold AUC Comparisons vs. {ref_mode} ===")
    for other_mode in pivoted.columns:
        if other_mode == ref_mode:
            continue
        pairs = pivoted[[ref_mode, other_mode]].dropna()
        if len(pairs) < 2:
            continue
        diff = pairs[ref_mode] - pairs[other_mode]
        t_stat, p_t = ttest_rel(pairs[ref_mode], pairs[other_mode])
        try:
            w_stat, p_w = wilcoxon(pairs[ref_mode], pairs[other_mode])
            w_str = f"W={w_stat:.4f}, p={p_w:.4f}"
        except ValueError:
            w_str = "W=N/A (diffs identical/zero)"
        print(
            f"  {ref_mode} vs {other_mode} (n={len(pairs)}): mean diff={diff.mean():+.4f} | "
            f"paired t={t_stat:+.4f}, p={p_t:.4f} | {w_str}"
        )


if __name__ == "__main__":
    set_seed()
    participants = load_ixi_participants(IXI_T1_DIR, IXI_XLS_PATH, task=TASK)

    site_counts = participants["Site"].value_counts()
    robust_test_sites = [
        site for site, cnt in site_counts.items()
        if cnt >= MIN_TEST_SAMPLES and participants[participants["Site"] == site]["label"].nunique() == 2
    ]
    print(f"Robust Test Sites (>= {MIN_TEST_SAMPLES} scans): {robust_test_sites}")

    all_experiment_results = []
    MODES = ["nyul_max_site", "nyul_all", "global_minmax", "global_zscore"]

    for mode in MODES:
        print(f"\n=== Running Mode: {mode.upper()} on IXI ({TASK}) ===")
        for fold_idx, test_site in enumerate(robust_test_sites, start=1):
            test_df = participants[participants["Site"] == test_site].reset_index(drop=True)
            trainval_df = participants[participants["Site"] != test_site].reset_index(drop=True)

            tr_df, val_df = train_test_split(
                trainval_df,
                test_size=0.15,
                random_state=RANDOM_SEED + fold_idx,
                stratify=trainval_df["label"],
            )

            nyul_params = None
            minmax_stats = None
            zscore_stats = None

            if mode == "nyul_all":
                nyul_params = train_nyul_landmarks(tr_df["image_path"].tolist())
                ref_label = "Pooled_Training"
            elif mode == "nyul_max_site":
                max_site_id = tr_df["Site"].value_counts().idxmax()
                nyul_params = train_nyul_landmarks(tr_df[tr_df["Site"] == max_site_id]["image_path"].tolist())
                ref_label = f"MaxSite_{max_site_id}"
            elif mode == "global_minmax":
                minmax_stats = fit_global_minmax(tr_df["image_path"].tolist())
                ref_label = f"TrainGlobal_{minmax_stats[0]:.2f}_{minmax_stats[1]:.2f}"
            elif mode == "global_zscore":
                zscore_stats = fit_global_zscore(tr_df["image_path"].tolist())
                ref_label = f"TrainGlobal_{zscore_stats[0]:.2f}_{zscore_stats[1]:.2f}"
            else:
                ref_label = "N/A"

            print(f"\n--- Fold {fold_idx}: Held-out Site = {test_site} (n={len(test_df)}) ---")
            metrics = run_training_fold(
                tr_df,
                val_df,
                test_df,
                mode,
                nyul_params=nyul_params,
                minmax_stats=minmax_stats,
                zscore_stats=zscore_stats,
            )
            print(f"  Test Bal Acc: {metrics['Balanced_Accuracy']:.4f} | Test AUC: {metrics['AUC']:.4f}")

            all_experiment_results.append({
                "Mode": mode,
                "Test_Site": test_site,
                "Reference": ref_label,
                **metrics,
            })

    results_df = pd.DataFrame(all_experiment_results)
    out_csv = OUTPUT_DIR / f"medicalnet_ixi_{TASK}_results.csv"
    results_df.to_csv(out_csv, index=False)
    print("\n=== FINAL IXI SUMMARY ===")
    print(results_df.groupby("Mode")[["Balanced_Accuracy", "AUC", "F1_Score"]].mean())
    print_paired_comparisons(results_df, ref_mode="nyul_max_site")
    print_paired_comparisons(results_df, ref_mode="global_minmax")
    print(f"\nSaved full results to: {out_csv}")
