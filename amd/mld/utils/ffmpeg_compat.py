"""Compatibility helpers for video export in environments without system ffmpeg."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def configure_skvideo_ffmpeg(
    ffmpeg_exe: str | os.PathLike[str] | None = None,
    *,
    skvideo_module: Any | None = None,
    skvideo_ffmpeg_module: Any | None = None,
) -> str:
    """Point scikit-video at an explicit ffmpeg binary and mark it available."""
    if ffmpeg_exe is None:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    ffmpeg_path = Path(ffmpeg_exe).resolve()
    ffmpeg_dir = str(ffmpeg_path.parent)
    ffmpeg_name = ffmpeg_path.name

    os.environ["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg_path)

    if skvideo_module is None:
        import skvideo

        skvideo_module = skvideo

    if skvideo_ffmpeg_module is None:
        import skvideo.io.ffmpeg as skvideo_ffmpeg_module

    for module in (skvideo_module, skvideo_ffmpeg_module):
        setattr(module, "_FFMPEG_PATH", ffmpeg_dir)
        setattr(module, "_FFMPEG_APPLICATION", ffmpeg_name)
        setattr(module, "_HAS_FFMPEG", 1)

    if hasattr(skvideo_module, "scan_ffmpeg"):
        skvideo_module.scan_ffmpeg()
        for attr_name in (
            "_FFMPEG_SUPPORTED_ENCODERS",
            "_FFMPEG_SUPPORTED_DECODERS",
            "_FFMPEG_MAJOR_VERSION",
            "_FFMPEG_MINOR_VERSION",
            "_FFMPEG_PATCH_VERSION",
        ):
            if hasattr(skvideo_module, attr_name):
                setattr(
                    skvideo_ffmpeg_module,
                    attr_name,
                    getattr(skvideo_module, attr_name),
                )

    return str(ffmpeg_path)
