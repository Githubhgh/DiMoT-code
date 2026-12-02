"""Compatibility helpers for reliable headless OpenGL rendering on Linux."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any


def configure_mesa_egl_compat(
    stdlib_path: str | os.PathLike[str] = "/lib/x86_64-linux-gnu/libstdc++.so.6",
    dri_path: str | os.PathLike[str] = "/usr/lib/x86_64-linux-gnu/dri",
    *,
    cdll_loader: Any | None = None,
) -> str | None:
    """Prefer the system libstdc++/Mesa DRI stack before creating EGL contexts."""
    stdlib = Path(stdlib_path)
    dri = Path(dri_path)

    if dri.is_dir():
        os.environ.setdefault("LIBGL_DRIVERS_PATH", str(dri))

    if not stdlib.is_file():
        return None

    stdlib_str = str(stdlib)
    preload = os.environ.get("LD_PRELOAD", "")
    preload_parts = [part for part in preload.split(":") if part]
    if stdlib_str not in preload_parts:
        os.environ["LD_PRELOAD"] = ":".join([stdlib_str, *preload_parts])

    loader = cdll_loader or ctypes.CDLL
    loader(stdlib_str, mode=ctypes.RTLD_GLOBAL)
    return stdlib_str


def patch_aitviewer_headless_backend(
    backend: str | None = None,
    *,
    window_cls: type[Any] | None = None,
) -> None:
    """Inject a default backend into moderngl-window's headless window."""
    if backend is None:
        backend = os.environ.get("AITVIEWER_GL_BACKEND", "egl")
    if not backend:
        return

    if window_cls is None:
        from moderngl_window.context.headless.window import Window as HeadlessWindow

        window_cls = HeadlessWindow

    original_init = getattr(window_cls, "__ild_original_init__", None)
    if original_init is None:
        original_init = window_cls.__init__
        window_cls.__ild_original_init__ = original_init

    current_backend = getattr(window_cls, "__ild_patched_backend__", None)
    if current_backend == backend:
        return

    def patched_init(self, **kwargs):
        kwargs.setdefault("backend", backend)
        return original_init(self, **kwargs)

    window_cls.__init__ = patched_init
    window_cls.__ild_patched_backend__ = backend
