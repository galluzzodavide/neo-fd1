"""INT8 post-training quantization and MCU deployment helpers for tinygfm.

Public API
----------
quantize_ptq(model, calibration_loader, device) -> nn.Module
    Static INT8 quantization via torch.quantization.
budget_check(model, max_flash_kb, max_ram_kb) -> dict
    Flash (param bytes) and peak-activation RAM budget estimate.
export_c_array(model, path) -> None
    Serialize weights as a ``uint8_t`` C array for STM32Cube.AI.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.quantization

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _collect_fuse_candidates(model: nn.Module) -> list[list[str]]:
    """Find Conv2d + BatchNorm2d (+ ReLU) sequences inside Sequential submodules."""
    candidates: list[list[str]] = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, nn.Sequential):
            continue
        prefix = mod_name + "." if mod_name else ""
        children = list(mod.named_children())
        i = 0
        while i < len(children):
            c_name, c_mod = children[i]
            if isinstance(c_mod, nn.Conv2d) and i + 1 < len(children):
                n_name, n_mod = children[i + 1]
                if isinstance(n_mod, nn.BatchNorm2d):
                    if i + 2 < len(children) and isinstance(children[i + 2][1], nn.ReLU):
                        candidates.append([
                            prefix + c_name,
                            prefix + n_name,
                            prefix + children[i + 2][0],
                        ])
                        i += 3
                        continue
                    candidates.append([prefix + c_name, prefix + n_name])
                    i += 2
                    continue
            i += 1
    return candidates


def _try_fuse(model: nn.Module) -> None:
    """Best-effort Conv+BN(+ReLU) fusion; silently no-ops on any error."""
    candidates = _collect_fuse_candidates(model)
    if not candidates:
        return
    try:
        torch.quantization.fuse_modules(model, candidates, inplace=True)
    except Exception:
        pass


def _get_first_in_channels(model: nn.Module) -> int:
    """Return in_channels of the first Conv layer found, or 4 as fallback."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            return m.in_channels
        # Quantized Conv stores in_channels as plain int attribute
        if hasattr(m, "in_channels") and isinstance(getattr(m, "in_channels"), int):
            return int(m.in_channels)
    return 4


# ---------------------------------------------------------------------------
# Quantization wrapper
# ---------------------------------------------------------------------------

class _QuantWrapper(nn.Module):
    """Adds QuantStub / DeQuantStub around any nn.Module for static PTQ."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.quant = torch.quantization.QuantStub()
        self.model = model
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with quantize → model → dequantize."""
        return self.dequant(self.model(self.quant(x)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def quantize_ptq(
    model: nn.Module,
    calibration_loader: "DataLoader",
    device: "torch.device | str",
    backend: str = "fbgemm",
) -> nn.Module:
    """Apply INT8 post-training static quantization.

    Args:
        model: Float32 student model to quantize (moved to CPU internally).
        calibration_loader: DataLoader yielding (x, y) batches used to
            calibrate per-tensor min/max observers.
        device: Ignored for PTQ (always runs on CPU); kept for API symmetry.
        backend: ``torch.quantization`` backend — ``'fbgemm'`` (x86 default)
            or ``'qnnpack'`` (ARM / mobile).

    Returns:
        Quantized ``nn.Module`` (CPU) with INT8 symmetric weights and
        asymmetric INT8 activations.  Logit output is dequantized to
        float32 so the returned model behaves like the original.
    """
    inner = model.cpu().eval()
    _try_fuse(inner)

    wrapped = _QuantWrapper(inner)
    wrapped.eval()

    try:
        qconfig = torch.quantization.get_default_qconfig(backend)
    except Exception:
        # Fallback to qnnpack on ARM or systems without fbgemm
        try:
            qconfig = torch.quantization.get_default_qconfig("qnnpack")
        except Exception:
            qconfig = torch.quantization.QConfig(
                activation=torch.quantization.MinMaxObserver.with_args(
                    qscheme=torch.per_tensor_affine, dtype=torch.quint8
                ),
                weight=torch.quantization.MinMaxObserver.with_args(
                    qscheme=torch.per_tensor_symmetric, dtype=torch.qint8
                ),
            )

    wrapped.qconfig = qconfig  # type: ignore[attr-defined]
    torch.quantization.prepare(wrapped, inplace=True)

    with torch.no_grad():
        for batch in calibration_loader:
            x, _ = batch
            wrapped(x.cpu())

    torch.quantization.convert(wrapped, inplace=True)
    wrapped.eval()
    return wrapped


def budget_check(
    model: nn.Module,
    max_flash_kb: float,
    max_ram_kb: float,
) -> dict:
    """Estimate INT8 flash and peak-activation RAM usage.

    Flash is ``n_parameters × 1 byte`` (one INT8 per weight element).
    Peak RAM is the largest single activation tensor (element count × 1 byte)
    observed during a dummy forward pass on a (1, C, 16, 16) input.

    Args:
        model: Any ``nn.Module`` (float32 or quantized).
        max_flash_kb: Flash budget in kilobytes.
        max_ram_kb: Peak activation RAM budget in kilobytes.

    Returns:
        dict with keys ``flash_kb`` (float), ``ram_kb`` (float), and
        ``ok`` (bool, True iff both budgets are satisfied).
    """
    n_params = sum(p.numel() for p in model.parameters())
    flash_kb = n_params / 1024.0

    in_ch = _get_first_in_channels(model)
    dummy = torch.zeros(1, in_ch, 16, 16)

    max_elems: list[int] = [0]
    handles: list = []

    def _hook(m: nn.Module, inp: tuple, out: object) -> None:
        if isinstance(out, torch.Tensor):
            n = out.numel()
            if n > max_elems[0]:
                max_elems[0] = n

    for m in model.modules():
        handles.append(m.register_forward_hook(_hook))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    ram_kb = max_elems[0] / 1024.0
    return {
        "flash_kb": flash_kb,
        "ram_kb": ram_kb,
        "ok": flash_kb <= max_flash_kb and ram_kb <= max_ram_kb,
    }


def export_c_array(model: nn.Module, path: str) -> None:
    """Export model weights as a ``uint8_t`` C array for STM32Cube.AI.

    Quantized tensors are stored via their integer representation (int8 →
    reinterpreted as uint8).  Float32 tensors are linearly mapped to
    [-127, 127] int8 then stored as unsigned bytes.  Other tensor types
    (e.g. int64 zero-points) are silently skipped.

    Args:
        model: Quantized or float32 ``nn.Module`` whose ``state_dict`` to export.
        path: Destination file path (e.g. ``weights.h``).
    """
    all_bytes = bytearray()

    for _name, val in model.state_dict().items():
        if not isinstance(val, torch.Tensor):
            continue
        try:
            if val.is_quantized:
                raw_np = val.int_repr().cpu().numpy().flatten().astype(np.int8)
                all_bytes.extend(raw_np.view(np.uint8).tobytes())
            elif val.is_floating_point():
                flat = val.detach().cpu().float().numpy().flatten()
                abs_max = float(np.abs(flat).max())
                if abs_max > 0.0:
                    v_int8 = (
                        np.round(flat / abs_max * 127.0)
                        .clip(-128, 127)
                        .astype(np.int8)
                    )
                else:
                    v_int8 = np.zeros(flat.shape, dtype=np.int8)
                all_bytes.extend(v_int8.view(np.uint8).tobytes())
            # int64 zero-points and other integer metadata: skip
        except Exception:
            pass

    lines = [
        "/* Auto-generated by tinygfm export_c_array — do not edit. */",
        "#include <stdint.h>",
        "",
        f"const uint8_t model_weights[{len(all_bytes)}U] = {{",
    ]
    for start in range(0, len(all_bytes), 16):
        chunk = all_bytes[start : start + 16]
        hex_vals = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"  {hex_vals},")
    lines += ["};", ""]

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
