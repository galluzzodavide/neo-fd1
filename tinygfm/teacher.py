"""Teacher adapter for Geospatial Foundation Model feature extraction.

The teacher model runs on the ground during training only and is never
deployed on board.  GFM checkpoints must be downloaded separately;
lightweight alias models (vit_tiny, vit_small, vit_base) use random
initialisation so tests and ablations need no network access.

Download locations are shown in the FileNotFoundError message when a
checkpoint is missing.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Public registry  model_name → (timm_model_id, feature_dim)
# ---------------------------------------------------------------------------

SUPPORTED_TEACHERS: Dict[str, Tuple[str, int]] = {
    # Geospatial Foundation Models — require a local checkpoint
    "prithvi_eo_v2_300m": ("vit_base_patch16_224",  768),
    "prithvi_eo_v2_600m": ("vit_large_patch16_224", 1024),
    "prithvi_eo_v2_tiny": ("vit_tiny_patch16_224",  192),
    "galileo":            ("vit_base_patch16_224",  768),
    "terramind":          ("vit_base_patch16_224",  768),
    "olmoe_earth":        ("vit_small_patch16_224", 384),
    # General-purpose control: loads timm pretrained weights on first use
    "dinov3_rgb":         ("vit_base_patch16_224",  768),
    # ViT aliases for ablations and unit tests (random init, no download)
    "vit_tiny":           ("vit_tiny_patch16_224",  192),
    "vit_small":          ("vit_small_patch16_224", 384),
    "vit_base":           ("vit_base_patch16_224",  768),
}

# GFM models that require a local checkpoint file
_CHECKPOINT_REQUIRED: FrozenSet[str] = frozenset({
    "prithvi_eo_v2_300m",
    "prithvi_eo_v2_600m",
    "prithvi_eo_v2_tiny",
    "galileo",
    "terramind",
    "olmoe_earth",
})

# Models that should load timm pretrained weights automatically (network needed)
_TIMM_PRETRAINED: FrozenSet[str] = frozenset({"dinov3_rgb"})

_DOWNLOAD_URLS: Dict[str, str] = {
    "prithvi_eo_v2_300m": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0",
    "prithvi_eo_v2_600m": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0",
    "prithvi_eo_v2_tiny": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0",
    "galileo":            "https://huggingface.co/allenai/galileo",
    "terramind":          "https://github.com/IBM/terramind",
    "olmoe_earth":        "https://huggingface.co/allenai/OLMo-EO",
}


def list_supported_teachers() -> List[str]:
    """Return the sorted list of supported teacher model names."""
    return sorted(SUPPORTED_TEACHERS)


# ---------------------------------------------------------------------------
# TeacherAdapter
# ---------------------------------------------------------------------------

class TeacherAdapter:
    """Wraps a frozen pretrained teacher model for feature extraction.

    The teacher is never updated during distillation; all parameters are
    frozen immediately after loading.

    Args:
        model_name: A key from :data:`SUPPORTED_TEACHERS`.
        checkpoint_path: Explicit path to a ``.pt`` / ``.pth`` file.
            When *None*, ``TINYGFM_TEACHER_DIR`` is consulted for GFM models.
            Non-GFM aliases (``vit_tiny`` etc.) ignore this argument.
        device: Torch device string (default ``"cpu"``).
        coupled_layers: Zero-based indices of ViT transformer blocks to
            hook for multi-scale feature extraction.  Empty means only the
            final pooled output is returned by :meth:`encode_multilevel`.

    Raises:
        ImportError: If ``torch`` or ``timm`` is not installed.
        ValueError: If *model_name* is not in :data:`SUPPORTED_TEACHERS`.
        FileNotFoundError: If a GFM checkpoint is required but not found.
    """

    def __init__(
        self,
        model_name: str,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        coupled_layers: Optional[List[int]] = None,
    ) -> None:
        try:
            import torch as _torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for TeacherAdapter. "
                "Install it with: pip install torch"
            ) from exc

        if model_name not in SUPPORTED_TEACHERS:
            raise ValueError(
                f"Unknown teacher {model_name!r}. "
                f"Supported: {list_supported_teachers()}"
            )

        self._model_name = model_name
        self._device = device
        self._coupled_layers: List[int] = list(coupled_layers or [])
        self._timm_id, self._feature_dim = SUPPORTED_TEACHERS[model_name]

        resolved = self._resolve_checkpoint(model_name, checkpoint_path)
        self._model = self._load_model(resolved)
        self._model.eval()
        self._model.to(device)

        # Slots populated on each forward pass by the registered hooks
        self._hook_outputs: List[Optional[object]] = []
        self._hooks: List[object] = []
        if self._coupled_layers:
            self._install_hooks()

    # ------------------------------------------------------------------
    # Checkpoint resolution (static: callable without torch)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_checkpoint(name: str, path: Optional[str]) -> Optional[str]:
        """Return a valid checkpoint file path, or *None* for non-GFM models.

        Args:
            name: Model name key from :data:`SUPPORTED_TEACHERS`.
            path: Explicit path supplied by the caller.

        Returns:
            Absolute path string, or ``None`` when no checkpoint is needed.

        Raises:
            FileNotFoundError: When *name* is in :data:`_CHECKPOINT_REQUIRED`
                but no checkpoint file can be located.
        """
        if name not in _CHECKPOINT_REQUIRED:
            return None

        if path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(
                    f"Teacher checkpoint not found: {p}\n"
                    f"Download '{name}' and supply the correct path."
                )
            return str(p)

        teacher_dir = os.environ.get("TINYGFM_TEACHER_DIR", "")
        if teacher_dir:
            base = Path(teacher_dir)
            for ext in (".pt", ".pth", ".bin"):
                candidate = base / f"{name}{ext}"
                if candidate.exists():
                    return str(candidate)

        url = _DOWNLOAD_URLS.get(name, "—")
        raise FileNotFoundError(
            f"No checkpoint found for teacher '{name}'.\n"
            f"\n"
            f"Fix one of the following:\n"
            f"  1. Pass checkpoint_path='/path/to/{name}.pt'\n"
            f"  2. export TINYGFM_TEACHER_DIR=/directory/with/checkpoints\n"
            f"\n"
            f"Download: {url}\n"
        )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, checkpoint_path: Optional[str]) -> object:
        """Instantiate backbone via timm, optionally loading GFM weights."""
        try:
            import timm as _timm
        except ImportError as exc:
            raise ImportError(
                "The 'timm' package is required for TeacherAdapter. "
                "Install it with: pip install timm"
            ) from exc

        import torch as _torch

        # Only download timm ImageNet/DINO pretrained weights for control models.
        # GFM models load their own weights from checkpoint_path.
        # ViT aliases use random init so tests run without network.
        pretrained = (checkpoint_path is None) and (
            self._model_name in _TIMM_PRETRAINED
        )

        model = _timm.create_model(
            self._timm_id,
            pretrained=pretrained,
            num_classes=0,  # drop classification head; outputs feature vector
        )

        if checkpoint_path is not None:
            state = _torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict):
                for key in ("model", "state_dict", "model_state_dict"):
                    if key in state:
                        state = state[key]
                        break
            missing, _ = model.load_state_dict(state, strict=False)
            if missing:
                warnings.warn(
                    f"TeacherAdapter '{self._model_name}': "
                    f"{len(missing)} keys missing from checkpoint.",
                    RuntimeWarning,
                    stacklevel=3,
                )

        for p in model.parameters():
            p.requires_grad_(False)

        return model

    # ------------------------------------------------------------------
    # Forward hooks for multi-scale feature extraction
    # ------------------------------------------------------------------

    def _install_hooks(self) -> None:
        """Register forward hooks on ViT transformer blocks."""
        blocks = getattr(self._model, "blocks", None)
        if blocks is None:
            warnings.warn(
                f"TeacherAdapter '{self._model_name}': model has no 'blocks' "
                "attribute; multi-scale hooks disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._coupled_layers = []
            return

        n_blocks = len(blocks)
        self._hook_outputs = [None] * len(self._coupled_layers)

        for slot, block_idx in enumerate(self._coupled_layers):
            if block_idx >= n_blocks:
                raise ValueError(
                    f"coupled_layers index {block_idx} out of range "
                    f"(model has {n_blocks} blocks)"
                )

            def _make_hook(s: int):
                def hook(module, inp, out):
                    # ViT block: (B, N_tokens, D); take CLS token → (B, D)
                    if out.dim() == 3:
                        self._hook_outputs[s] = out[:, 0, :].detach()
                    else:
                        self._hook_outputs[s] = out.detach()
                return hook

            h = blocks[block_idx].register_forward_hook(_make_hook(slot))
            self._hooks.append(h)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, x: object) -> object:
        """Extract final pooled features from a batch of patches.

        Args:
            x: ``(B, C, H, W)`` float32 tensor of satellite patches.
                Patches smaller than the model's expected spatial size (e.g.
                16×16 vs 224×224 for ViT) are bilinearly upsampled before
                the forward pass, so 16×16 Laika-style patches work out of
                the box.

        Returns:
            ``(B, feature_dim)`` float32 feature tensor, detached from graph.
        """
        import torch as _torch
        import torch.nn.functional as _F

        x = x.to(self._device)  # type: ignore[union-attr]
        self._hook_outputs = [None] * len(self._coupled_layers)

        # Resize patches to match the model's expected H×W when necessary.
        # timm ViTs store the expected size in patch_embed.img_size.
        patch_embed = getattr(self._model, "patch_embed", None)
        if patch_embed is not None:
            expected = getattr(patch_embed, "img_size", None)
            if expected is not None:
                h_exp, w_exp = int(expected[0]), int(expected[1])
                if x.shape[2] != h_exp or x.shape[3] != w_exp:  # type: ignore[index]
                    x = _F.interpolate(
                        x.float(),  # type: ignore[union-attr]
                        size=(h_exp, w_exp),
                        mode="bilinear",
                        align_corners=False,
                    )

        with _torch.no_grad():
            out = self._model(x)
        # timm with num_classes=0 returns (B, D) for most ViT models.
        # Some variants return (B, N, D); mean-pool over token dimension.
        if out.dim() == 3:
            out = out.mean(dim=1)
        return out

    def encode_multilevel(self, x: object) -> List[object]:
        """Extract features from each coupled layer plus the final layer.

        Args:
            x: ``(B, C, H, W)`` float32 tensor.

        Returns:
            List of ``(B, D_i)`` tensors — one per ``coupled_layers`` entry
            followed by the final pooled output.
        """
        final = self.encode(x)  # triggers hooks as a side-effect
        return list(self._hook_outputs) + [final]

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @property
    def feature_dim(self) -> int:
        """Dimensionality of the final output feature vector."""
        return self._feature_dim

    @property
    def model_name(self) -> str:
        """Name of the teacher model."""
        return self._model_name

    @property
    def num_coupled_layers(self) -> int:
        """Number of intermediate ViT blocks being extracted."""
        return len(self._coupled_layers)

    def __repr__(self) -> str:
        return (
            f"TeacherAdapter("
            f"model_name={self._model_name!r}, "
            f"feature_dim={self._feature_dim}, "
            f"device={self._device!r}, "
            f"coupled_layers={self._coupled_layers})"
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_teacher(
    model_name: str,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
    coupled_layers: Optional[List[int]] = None,
) -> TeacherAdapter:
    """Convenience factory for :class:`TeacherAdapter`.

    Args:
        model_name: A key from :data:`SUPPORTED_TEACHERS`.
        checkpoint_path: Optional local checkpoint path.
        device: Torch device string.
        coupled_layers: ViT block indices to hook for multi-scale features.

    Returns:
        A frozen :class:`TeacherAdapter` ready for feature extraction.

    Raises:
        ImportError: If ``torch`` or ``timm`` is not installed.
        FileNotFoundError: If a GFM checkpoint is required but absent.
        ValueError: If *model_name* is not recognised.
    """
    return TeacherAdapter(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
        coupled_layers=coupled_layers,
    )


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------

def extract_features(
    teacher: TeacherAdapter,
    dataset: object,
    cache_dir: Union[str, Path],
    device: str = "cpu",
    batch_size: int = 64,
    cache_key: Optional[str] = None,
) -> "object":
    """Extract and cache teacher embeddings for an entire dataset.

    Runs :meth:`TeacherAdapter.encode` in mini-batches and saves the result
    to ``{cache_dir}/{cache_key}.npy``.  On subsequent calls with the same
    key the file is loaded directly — no forward pass runs.

    Args:
        teacher: Frozen :class:`TeacherAdapter`.
        dataset: Object with ``__len__`` and ``__getitem__`` returning
            ``(x, y)`` pairs where ``x`` is a float32 NumPy array ``(C, H, W)``.
        cache_dir: Directory for the ``.npy`` cache file.  Created if absent.
        device: Torch device string.  The teacher model is moved here before
            the forward pass.
        batch_size: Samples per forward pass.
        cache_key: Filename stem for the cache.  Defaults to
            ``"{teacher.model_name}_{len(dataset)}"``.

    Returns:
        Float32 NumPy array of shape ``(N, feature_dim)``.

    Raises:
        ImportError: If ``torch`` or ``numpy`` is not installed.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("NumPy is required for extract_features.") from exc
    try:
        import torch as _torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for extract_features.") from exc

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    if cache_key is None:
        cache_key = f"{teacher.model_name}_{len(dataset)}"  # type: ignore[arg-type]
    cache_file = cache_path / f"{cache_key}.npy"

    if cache_file.exists():
        return np.load(str(cache_file))

    # Move teacher to the requested device for this extraction run.
    teacher._model.to(device)
    teacher._device = device
    teacher._model.eval()

    all_features = []
    n: int = len(dataset)  # type: ignore[arg-type]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xs = []
        for i in range(start, end):
            x, _ = dataset[i]  # type: ignore[index]
            xs.append(x)
        x_arr = np.stack(xs, axis=0)                        # (B, C, H, W)
        x_tensor = _torch.from_numpy(x_arr).float()
        feat = teacher.encode(x_tensor)                     # (B, feature_dim)
        all_features.append(feat.cpu().numpy())

    features = np.concatenate(all_features, axis=0)         # (N, feature_dim)
    np.save(str(cache_file), features)
    return features
