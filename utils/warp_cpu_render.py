"""Compatibility for Warp 1.8.0 OpenGL rendering without a CUDA driver."""

from contextlib import contextmanager

import warp as wp


@contextmanager
def cpu_opengl_buffers():
    """Use pageable staging memory for CPU GL buffers during this context.

    Warp 1.8.0's GL copy fallback unconditionally allocates pinned host memory,
    which needs a CUDA driver even when simulation and rendering use CPU
    arrays. Preallocate ordinary CPU buffers and retain Warp's GL copy logic.
    CUDA buffers and other Warp versions keep their original behavior.
    """
    if wp.__version__ != "1.8.0":
        yield
        return

    original_map = wp.RegisteredGLBuffer.map

    def map_buffer(buffer, dtype, shape):
        if buffer.resource is None and buffer.device.is_cpu and buffer.fallback_to_copy:
            shape = (shape,) if isinstance(shape, int) else tuple(shape)
            if (buffer.warp_buffer is None or buffer.warp_buffer.dtype != dtype
                    or buffer.warp_buffer.shape != shape):
                buffer.warp_buffer = wp.empty(shape, dtype=dtype, device="cpu")
                buffer.warp_buffer_cpu = wp.empty(shape, dtype=dtype, device="cpu")
        return original_map(buffer, dtype, shape)

    wp.RegisteredGLBuffer.map = map_buffer
    try:
        yield
    finally:
        wp.RegisteredGLBuffer.map = original_map
