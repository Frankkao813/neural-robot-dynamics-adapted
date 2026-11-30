"""Check CPU GL transfers without a display or CUDA driver."""

import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import warp as wp

from utils.warp_cpu_render import cpu_opengl_buffers


@unittest.skipUnless(wp.__version__ == "1.8.0", "Warp 1.8.0 compatibility")
class CpuRenderTests(unittest.TestCase):
    def test_cpu_read_write_resize_without_pinned_allocations(self):
        source = np.array([1, 2, 3], dtype=np.float32)
        uploaded = []
        gl = SimpleNamespace(
            GL_ARRAY_BUFFER=1, GL_DYNAMIC_DRAW=2,
            glBindBuffer=Mock(),
            glGetBufferSubData=lambda target, offset, size, ptr: ctypes.memmove(
                ptr, source.ctypes.data, size),
            glBufferData=lambda target, size, ptr, usage: uploaded.append(
                ctypes.string_at(ptr, size)),
        )
        buffer = SimpleNamespace(
            resource=None, device=wp.get_device("cpu"), fallback_to_copy=True,
            warp_buffer=None, warp_buffer_cpu=None, gl_buffer_id=1,
            flags=wp.RegisteredGLBuffer.NONE,
            NONE=wp.RegisteredGLBuffer.NONE,
            READ_ONLY=wp.RegisteredGLBuffer.READ_ONLY,
            WRITE_DISCARD=wp.RegisteredGLBuffer.WRITE_DISCARD,
        )
        allocate = wp.empty

        def cpu_allocate(*args, **kwargs):
            self.assertFalse(kwargs.get("pinned", False), "Pinned memory needs CUDA")
            return allocate(*args, **kwargs)

        with patch.dict("sys.modules", {"pyglet": SimpleNamespace(gl=gl)}):
            with patch.object(wp, "empty", side_effect=cpu_allocate), cpu_opengl_buffers():
                values = wp.RegisteredGLBuffer.map(buffer, wp.float32, (3,))
                np.testing.assert_array_equal(values.numpy(), source)
                values.assign(source * 2)
                wp.RegisteredGLBuffer.unmap(buffer)
                np.testing.assert_array_equal(np.frombuffer(uploaded[0], np.float32), source * 2)
                buffer.flags = buffer.WRITE_DISCARD
                resized = wp.RegisteredGLBuffer.map(buffer, wp.float32, 5)
                self.assertEqual(resized.shape, (5,))

    def test_original_method_restored_after_failure(self):
        original = wp.RegisteredGLBuffer.map
        with self.assertRaisesRegex(RuntimeError, "render failure"):
            with cpu_opengl_buffers():
                raise RuntimeError("render failure")
        self.assertIs(wp.RegisteredGLBuffer.map, original)


if __name__ == "__main__":
    unittest.main()
