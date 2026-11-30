"""Student CNN architectures.

PyTorch is an optional dependency at the package level; importing this module
without torch installed is safe — model symbols simply will not be available.
"""

try:
    from tinygfm.models.student import (
        TinyCNN,
        MicroCNN,
        NanoCNN,
        count_parameters,
        build_student,
        export_to_onnx,
    )

    __all__ = [
        "TinyCNN",
        "MicroCNN",
        "NanoCNN",
        "count_parameters",
        "build_student",
        "export_to_onnx",
    ]
except ImportError:
    # torch not installed; model symbols unavailable
    __all__ = []
