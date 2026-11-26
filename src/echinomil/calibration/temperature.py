"""LBFGS scalar temperature scaling for patient-level MIL logits.

Temperature scaling fits a single positive scalar ``T`` on inner-validation
patient logits by minimizing binary cross-entropy (negative log-likelihood),
without touching Stage-1 image logits or outer-test labels. For five-fold
external inference, each fold scales its own patient logits by its own
inner-validation temperature, and the final ensemble CE probability is the
arithmetic mean of the five calibrated fold CE probabilities.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_THRESHOLD: float = 0.5


def _validate_temperature(temperature: float) -> float:
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Temperature must be finite and strictly positive, got {temperature!r}.")
    return temp


def apply_temperature(logits: np.ndarray | Sequence[float], temperature: float = 1.0) -> np.ndarray:
    """Divide patient logits by a positive scalar temperature ``T``.

    Args:
        logits: Array of shape ``(2,)`` for a single patient or ``(N, 2)`` for
            a cohort of ``N`` patients, ordered as ``[logit_AE, logit_CE]``.
        temperature: Positive scalar temperature ``T > 0``.

    Returns:
        Scaled logits as a ``float64`` NumPy array with the same shape as input.
    """
    temp = _validate_temperature(temperature)
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.shape[-1] != 2:
        raise ValueError(f"Expected logits with shape (2,) or (N, 2), got {arr.shape}.")
    return arr / max(temp, 1e-6)


def softmax_with_temperature(
    logits: np.ndarray | Sequence[float],
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute numerically stable softmax probabilities after temperature scaling.

    Args:
        logits: Array of shape ``(2,)`` or ``(N, 2)`` (columns ``[AE, CE]``).
        temperature: Positive scalar temperature ``T > 0``.

    Returns:
        Probabilities as a ``float64`` NumPy array with the same shape as input.
    """
    scaled = apply_temperature(logits, temperature=temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def fit_temperature(
    val_logits: np.ndarray | torch.Tensor,
    val_labels: np.ndarray | torch.Tensor | Sequence[int],
    *,
    lr: float = 0.1,
    max_iter: int = 200,
    tolerance_grad: float = 1e-7,
    min_temperature: float = 1e-4,
    max_temperature: float = 1e4,
) -> float:
    """Fit a single positive scalar temperature ``T`` via LBFGS minimizing NLL.

    Optimizes ``log_T`` initialized at ``0.0`` (``T = 1.0``) using PyTorch LBFGS
    on ``val_logits`` (shape ``(N, 2)``) and binary integer ``val_labels``
    (``0`` = AE, ``1`` = CE).

    Args:
        val_logits: Inner-validation patient logits of shape ``(N, 2)``.
        val_labels: Binary ground-truth labels of shape ``(N,)`` with values in ``{0, 1}``.
        lr: LBFGS step size (default ``0.1``).
        max_iter: Maximum LBFGS iterations (default ``200``).
        tolerance_grad: LBFGS gradient norm stopping tolerance (default ``1e-7``).
        min_temperature: Lower clamp for numerical safety (default ``1e-4``).
        max_temperature: Upper clamp for numerical safety (default ``1e4``).

    Returns:
        Fitted positive scalar temperature ``T``.
    """
    logits_np = np.asarray(
        val_logits.detach().cpu().numpy() if isinstance(val_logits, torch.Tensor) else val_logits,
        dtype=np.float32,
    )
    labels_np = np.asarray(
        val_labels.detach().cpu().numpy() if isinstance(val_labels, torch.Tensor) else val_labels,
        dtype=np.int64,
    )
    if logits_np.ndim != 2 or logits_np.shape[1] != 2 or len(logits_np) == 0:
        raise ValueError(f"val_logits must have non-empty shape (N, 2), got {logits_np.shape}.")
    if labels_np.ndim != 1 or len(labels_np) != len(logits_np):
        raise ValueError(
            f"val_labels length ({len(labels_np)}) must match val_logits ({len(logits_np)})."
        )
    if not np.all(np.isfinite(logits_np)):
        raise ValueError("val_logits contains non-finite values.")
    unique_labels = set(labels_np.tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"val_labels must only contain 0 (AE) and 1 (CE), got {sorted(unique_labels)}.")

    logits_t = torch.tensor(logits_np, dtype=torch.float32)
    labels_t = torch.tensor(labels_np, dtype=torch.long)
    log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temp],
        lr=float(lr),
        max_iter=int(max_iter),
        tolerance_grad=float(tolerance_grad),
    )

    min_log_t = math.log(float(min_temperature))
    max_log_t = math.log(float(max_temperature))

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        clamped_log_t = torch.clamp(log_temp, min=min_log_t, max=max_log_t)
        temperature = clamped_log_t.exp()
        loss = F.cross_entropy(logits_t / temperature, labels_t)
        loss.backward()
        return loss.detach()

    optimizer.step(closure)
    fitted_t = float(torch.clamp(log_temp.detach(), min=min_log_t, max=max_log_t).exp().item())
    return _validate_temperature(fitted_t)


def preserve_raw_probability_order(
    raw_probabilities: np.ndarray | Sequence[float],
    scaled_probabilities: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Break float64 saturation ties while preserving the exact weak order of raw probs.

    Because temperature scaling with ``T > 0`` is strictly monotonic in exact
    arithmetic, floating-point saturation near 0 or 1 should never change
    rank-based metrics such as AUROC.
    """
    raw = np.asarray(raw_probabilities, dtype=np.float64)
    scaled = np.clip(np.asarray(scaled_probabilities, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    if raw.shape != scaled.shape or raw.ndim != 1:
        raise ValueError("raw_probabilities and scaled_probabilities must be aligned 1-D vectors.")
    output = np.empty_like(scaled)
    previous: Optional[float] = None
    for value in np.unique(raw):
        mask = raw == value
        candidate = float(np.mean(scaled[mask]))
        if previous is not None and candidate <= previous:
            candidate = float(np.nextafter(previous, 1.0))
        if not candidate < 1.0:
            raise RuntimeError("Could not represent strictly monotonic temperature-scaled probabilities.")
        output[mask] = candidate
        previous = candidate
    return output


def _binary_nll(labels: np.ndarray, ce_probs: np.ndarray) -> float:
    clipped = np.clip(np.asarray(ce_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))


def _binary_brier(labels: np.ndarray, ce_probs: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(ce_probs, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def calibrate_fold_logits(
    val_logits: np.ndarray,
    val_labels: np.ndarray | Sequence[int],
    test_logits: Optional[np.ndarray] = None,
    test_labels: Optional[np.ndarray | Sequence[int]] = None,
    *,
    preserve_order: bool = False,
    lr: float = 0.1,
    max_iter: int = 200,
    tolerance_grad: float = 1e-7,
) -> Dict[str, Any]:
    """Fit scalar temperature ``T`` on inner-val logits and apply to val and test logits.

    Test logits/labels are NEVER used to fit ``T``; ``test_labels`` (if given)
    is only used to report pre- and post-calibration NLL and Brier diagnostics.

    Args:
        val_logits: Validation patient logits, shape ``(N_val, 2)``.
        val_labels: Validation labels, shape ``(N_val,)``.
        test_logits: Optional test patient logits, shape ``(N_test, 2)``.
        test_labels: Optional test labels, shape ``(N_test,)``.
        preserve_order: If True, apply ``preserve_raw_probability_order`` to
            prevent float64 saturation ties on extreme logits.
        lr: LBFGS learning rate.
        max_iter: LBFGS max iterations.
        tolerance_grad: LBFGS gradient tolerance.

    Returns:
        Dictionary containing fitted ``temperature``, ``val_probs_raw``,
        ``val_probs_calibrated``, ``val_ce_prob_raw``, ``val_ce_prob_calibrated``,
        ``val_nll_raw``, ``val_nll_calibrated``, ``val_brier_raw``,
        ``val_brier_calibrated``, and (when ``test_logits`` is provided)
        corresponding ``test_*`` entries.
    """
    val_logits_arr = np.asarray(val_logits, dtype=np.float64)
    val_labels_arr = np.asarray(val_labels, dtype=np.int64)

    temperature = fit_temperature(
        val_logits_arr,
        val_labels_arr,
        lr=lr,
        max_iter=max_iter,
        tolerance_grad=tolerance_grad,
    )

    val_probs_raw = softmax_with_temperature(val_logits_arr, temperature=1.0)
    val_probs_ts = softmax_with_temperature(val_logits_arr, temperature=temperature)
    val_ce_raw = val_probs_raw[:, 1]
    val_ce_ts = (
        preserve_raw_probability_order(val_ce_raw, val_probs_ts[:, 1])
        if preserve_order
        else val_probs_ts[:, 1]
    )

    result: Dict[str, Any] = {
        "temperature": temperature,
        "n_val": int(len(val_labels_arr)),
        "val_probs_raw": val_probs_raw,
        "val_probs_calibrated": np.column_stack([1.0 - val_ce_ts, val_ce_ts]),
        "val_ce_prob_raw": val_ce_raw,
        "val_ce_prob_calibrated": val_ce_ts,
        "val_nll_raw": _binary_nll(val_labels_arr, val_ce_raw),
        "val_nll_calibrated": _binary_nll(val_labels_arr, val_ce_ts),
        "val_brier_raw": _binary_brier(val_labels_arr, val_ce_raw),
        "val_brier_calibrated": _binary_brier(val_labels_arr, val_ce_ts),
    }

    if test_logits is not None:
        test_logits_arr = np.asarray(test_logits, dtype=np.float64)
        test_probs_raw = softmax_with_temperature(test_logits_arr, temperature=1.0)
        test_probs_ts = softmax_with_temperature(test_logits_arr, temperature=temperature)
        test_ce_raw = test_probs_raw[:, 1]
        test_ce_ts = (
            preserve_raw_probability_order(test_ce_raw, test_probs_ts[:, 1])
            if preserve_order
            else test_probs_ts[:, 1]
        )
        result.update(
            {
                "n_test": int(len(test_logits_arr)),
                "test_probs_raw": test_probs_raw,
                "test_probs_calibrated": np.column_stack([1.0 - test_ce_ts, test_ce_ts]),
                "test_ce_prob_raw": test_ce_raw,
                "test_ce_prob_calibrated": test_ce_ts,
            }
        )
        if test_labels is not None:
            test_labels_arr = np.asarray(test_labels, dtype=np.int64)
            if len(test_labels_arr) != len(test_logits_arr):
                raise ValueError("test_labels length must match test_logits.")
            result.update(
                {
                    "test_nll_raw": _binary_nll(test_labels_arr, test_ce_raw),
                    "test_nll_calibrated": _binary_nll(test_labels_arr, test_ce_ts),
                    "test_brier_raw": _binary_brier(test_labels_arr, test_ce_raw),
                    "test_brier_calibrated": _binary_brier(test_labels_arr, test_ce_ts),
                }
            )
    return result


def ensemble_calibrated_probabilities(
    fold_logits: Sequence[np.ndarray],
    temperatures: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """Average temperature-scaled CE probabilities across CV folds.

    Args:
        fold_logits: Sequence of ``K`` arrays, each of shape ``(N, 2)`` or ``(2,)``.
        temperatures: Sequence of ``K`` positive scalar temperatures, one per fold.
        threshold: Fixed binary decision threshold (default ``0.5``; CE if ``>= 0.5``).

    Returns:
        Dictionary with ``ensemble_ce_prob``, ``ensemble_raw_ce_prob``,
        ``fold_ce_probs_calibrated``, ``fold_ce_probs_raw``,
        ``fold_ce_prob_sd``, ``predicted_numeric``, and ``predicted_class``.
    """
    if len(fold_logits) == 0 or len(fold_logits) != len(temperatures):
        raise ValueError(
            f"fold_logits ({len(fold_logits)}) and temperatures ({len(temperatures)}) must have equal non-zero length."
        )
    per_fold_raw: List[np.ndarray] = []
    per_fold_ts: List[np.ndarray] = []
    single_patient = np.asarray(fold_logits[0]).ndim == 1

    for logits_k, temp_k in zip(fold_logits, temperatures):
        arr = np.asarray(logits_k, dtype=np.float64)
        if single_patient:
            if arr.shape != (2,):
                raise ValueError(f"Expected shape (2,) for single patient, got {arr.shape}.")
            arr_2d = arr[None, :]
        else:
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"Expected shape (N, 2), got {arr.shape}.")
            arr_2d = arr
        per_fold_raw.append(softmax_with_temperature(arr_2d, temperature=1.0)[:, 1])
        per_fold_ts.append(softmax_with_temperature(arr_2d, temperature=temp_k)[:, 1])

    stacked_raw = np.stack(per_fold_raw, axis=0)  # (K, N)
    stacked_ts = np.stack(per_fold_ts, axis=0)  # (K, N)
    ensemble_raw = np.mean(stacked_raw, axis=0)
    ensemble_ts = np.mean(stacked_ts, axis=0)
    fold_sd = np.std(stacked_ts, axis=0, ddof=1) if stacked_ts.shape[0] > 1 else np.zeros_like(ensemble_ts)
    pred_numeric = (ensemble_ts >= float(threshold)).astype(np.int64)

    if single_patient:
        p_val = float(ensemble_ts[0])
        return {
            "ensemble_ce_prob": p_val,
            "ensemble_raw_ce_prob": float(ensemble_raw[0]),
            "fold_ce_probs_calibrated": [float(v) for v in stacked_ts[:, 0]],
            "fold_ce_probs_raw": [float(v) for v in stacked_raw[:, 0]],
            "fold_ce_prob_sd": float(fold_sd[0]),
            "threshold": float(threshold),
            "predicted_numeric": int(pred_numeric[0]),
            "predicted_class": "CE" if int(pred_numeric[0]) == 1 else "AE",
        }

    return {
        "ensemble_ce_prob": ensemble_ts,
        "ensemble_raw_ce_prob": ensemble_raw,
        "fold_ce_probs_calibrated": stacked_ts,
        "fold_ce_probs_raw": stacked_raw,
        "fold_ce_prob_sd": fold_sd,
        "threshold": float(threshold),
        "predicted_numeric": pred_numeric,
        "predicted_class": ["CE" if int(v) == 1 else "AE" for v in pred_numeric],
    }


def save_temperatures(
    temperatures: Mapping[int, float] | Sequence[float],
    output_path: Union[str, Path],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Persist per-fold scalar temperatures to a clean JSON file."""
    if isinstance(temperatures, Mapping):
        fold_map = {
            int(k): _validate_temperature(v)
            for k, v in sorted(temperatures.items(), key=lambda kv: int(kv[0]))
        }
    else:
        fold_map = {idx: _validate_temperature(val) for idx, val in enumerate(temperatures)}

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "calibration_method": "temperature_scaling_lbfgs_nll",
        "fit_split": "inner_val",
        "threshold": DEFAULT_THRESHOLD,
        "folds": {str(k): v for k, v in fold_map.items()},
        "temperatures": [fold_map[k] for k in sorted(fold_map)],
    }
    if metadata:
        payload["metadata"] = dict(metadata)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return out_path


def load_temperatures(
    source: Union[str, Path, Mapping[Any, Any], Sequence[float]],
    fold_ids: Optional[Iterable[int]] = None,
) -> Dict[int, float]:
    """Load per-fold positive scalar temperatures from JSON path, dict, or list.

    Supported JSON formats:
    - ``{"folds": {"0": 2.88, ...}}`` or ``{"fold_temperatures": {"0": 2.88, ...}}``
    - ``{"temperatures": [2.88, ...]}``
    - ``{"0": 2.88, "1": 2.04, ...}``
    - ``[2.88, 2.04, ...]``
    - ``[{"fold_id": 0, "temperature": 2.88}, ...]``
    """
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    fold_map: Dict[int, float] = {}
    if isinstance(raw, Mapping):
        if "folds" in raw and isinstance(raw["folds"], Mapping):
            for k, v in raw["folds"].items():
                val = v["temperature"] if isinstance(v, Mapping) else v
                fold_map[int(str(k).replace("fold_", ""))] = _validate_temperature(val)
        elif "fold_temperatures" in raw and isinstance(raw["fold_temperatures"], Mapping):
            for k, v in raw["fold_temperatures"].items():
                fold_map[int(str(k).replace("fold_", ""))] = _validate_temperature(v)
        elif "temperatures" in raw and isinstance(raw["temperatures"], Sequence):
            for idx, v in enumerate(raw["temperatures"]):
                fold_map[idx] = _validate_temperature(v)
        else:
            for k, v in raw.items():
                key_str = str(k).replace("fold_", "")
                if key_str.isdigit():
                    val = v["temperature"] if isinstance(v, Mapping) else v
                    fold_map[int(key_str)] = _validate_temperature(val)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if raw and isinstance(raw[0], Mapping):
            for row in raw:
                fid = int(row["fold_id"])
                val = _validate_temperature(row["temperature"])
                if fid in fold_map and not math.isclose(fold_map[fid], val, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"Conflicting temperatures for fold {fid}: {fold_map[fid]} vs {val}")
                fold_map[fid] = val
        else:
            for idx, val in enumerate(raw):
                fold_map[idx] = _validate_temperature(val)
    else:
        raise TypeError(f"Unsupported temperatures source type: {type(source).__name__}")

    if not fold_map:
        raise ValueError("No valid fold temperatures found in source.")

    if fold_ids is not None:
        requested = [int(f) for f in fold_ids]
        missing = [f for f in requested if f not in fold_map]
        if missing:
            raise KeyError(f"Missing temperatures for folds: {missing}")
        return {f: fold_map[f] for f in requested}

    return dict(sorted(fold_map.items()))
