"""Build and call the coarse-grained CPU kernel for Kimi MLA decode.

An explicitly requested native kernel never falls back to the PyTorch path, so a
failed build cannot silently change what an experiment measures.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import torch


SOURCE = Path(__file__).with_name('kimi_cpu_kernel.c')
# A 2048-token claim then splits into 16 pieces, enough to balance six threads.
DEFAULT_CHUNK = 64
DEFAULT_SPIN_US = 200
_ERRORS = {1: 'invalid arguments', 2: 'non-finite scores', 3: 'out of memory'}
_libraries = {}


def _architecture_flags():
    if platform.machine() in ('x86_64', 'AMD64'):
        return ['-march=native', '-mprefer-vector-width=512']
    return []


def build_kernel(directory=None):
    """Compile for this machine into a source-addressed file, reusing it if present."""
    # GCC's -std=c11 turns FMA contraction off, and the hot loops are written as a += b*c.
    flags = ['-O3', '-std=c11', '-ffp-contract=fast', '-fPIC', '-shared', '-pthread',
             '-fno-math-errno', '-fno-trapping-math', '-fno-strict-aliasing', '-Wno-psabi',
             *_architecture_flags()]
    source = SOURCE.read_bytes()
    identity = hashlib.sha256(source + ' '.join(flags).encode()).hexdigest()[:16]
    root = Path(directory or os.environ.get('KIMI_NATIVE_DIR') or tempfile.gettempdir())
    output = root/f'kimi_cpu_kernel-{platform.machine()}-{identity}.so'
    if output.exists():
        return output
    root.mkdir(parents=True, exist_ok=True)
    descriptor, partial = tempfile.mkstemp(dir=root, suffix='.so')
    os.close(descriptor)
    try:
        subprocess.run([os.environ.get('CC', 'cc'), *flags, str(SOURCE), '-o', partial, '-lm'],
                       check=True, capture_output=True, text=True)
        os.chmod(partial, 0o700)
        os.replace(partial, output)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'Native CPU kernel failed to build:\n{error.stderr}') from error
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return output


def _load():
    path = build_kernel()
    if path not in _libraries:
        library = ctypes.CDLL(str(path))
        library.kimi_pool_create.restype = ctypes.c_void_p
        library.kimi_pool_create.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int)
        library.kimi_pool_destroy.restype = None
        library.kimi_pool_destroy.argtypes = (ctypes.c_void_p,)
        library.kimi_begin.restype = ctypes.c_int
        library.kimi_begin.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
        library.kimi_update.restype = ctypes.c_int
        library.kimi_update.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
        library.kimi_finish.restype = ctypes.c_int
        library.kimi_finish.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        library.kimi_set_profile.restype = None
        library.kimi_set_profile.argtypes = (ctypes.c_void_p, ctypes.c_int)
        library.kimi_read_profile.restype = None
        library.kimi_read_profile.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
        _libraries[path] = library
    return _libraries[path]


class NativeSoftmax:
    """The ``_OnlineSoftmax`` interface over the kernel's single active state."""
    def __init__(self, kernel, q_latent, q_shared, scale):
        self.kernel = kernel
        ql = q_latent[:, 0].float().contiguous()
        qs = q_shared[:, 0].float().contiguous()
        if ql.device.type != 'cpu' or qs.device.type != 'cpu' or ql.shape[0] != qs.shape[0]:
            raise ValueError('Native softmax needs matching CPU queries')
        self.heads, self.rank = ql.shape
        self.shared = qs.shape[1]
        kernel._active = None
        kernel._check(kernel.library.kimi_begin(kernel.pool, self.heads, self.rank, self.shared,
                                                float(scale), ql.data_ptr(), qs.data_ptr(),
                                                kernel.chunk))
        kernel._active = self

    def _require_active(self):
        # The C state belongs to the latest begin, and its shape sizes every write.
        if self.kernel._active is not self:
            raise RuntimeError('Native softmax state is stale or failed')

    def update(self, latent_tile, shared_tile):
        self._require_active()
        if (latent_tile.dtype != torch.bfloat16 or shared_tile.dtype != torch.bfloat16
                or latent_tile.device.type != 'cpu' or shared_tile.device.type != 'cpu'):
            raise ValueError('Native softmax needs BF16 history on CPU')
        if (latent_tile.shape != (latent_tile.shape[0], self.rank)
                or shared_tile.shape != (latent_tile.shape[0], self.shared)):
            raise ValueError('History tile shape disagrees with the query')
        if not latent_tile.is_contiguous() or not shared_tile.is_contiguous():
            raise ValueError('Native softmax needs contiguous history tiles')
        if latent_tile.shape[0] == 0:  # Empty tensors have null data pointers.
            return
        try:
            self.kernel._check(self.kernel.library.kimi_update(
                self.kernel.pool, latent_tile.data_ptr(), shared_tile.data_ptr(),
                latent_tile.shape[0]))
        except RuntimeError:
            # Earlier windows may already be folded, so this state cannot be finished or retried.
            self.kernel._active = None
            raise

    def finish(self):
        self._require_active()
        output = torch.empty((self.heads, 1, self.rank), dtype=torch.float32, device='cpu')
        lse = torch.empty((self.heads, 1), dtype=torch.float32, device='cpu')
        self.kernel._check(self.kernel.library.kimi_finish(self.kernel.pool, output.data_ptr(),
                                                           lse.data_ptr()))
        return output, lse


class NativeCpuKernel:
    """One thread pool. The calling thread is a worker, so use it from one thread."""
    def __init__(self, threads, cpus=None, chunk=DEFAULT_CHUNK, spin_us=DEFAULT_SPIN_US):
        if threads < 1 or chunk < 1 or spin_us < 0:
            raise ValueError('Native kernel needs positive threads and chunk size')
        if cpus is not None and len(cpus) < threads:
            raise ValueError('Native kernel needs one CPU per thread')
        self.library = _load()
        self.threads = threads
        self.chunk = chunk
        self._active = None
        pinned = None if cpus is None else (ctypes.c_int * threads)(*tuple(cpus)[:threads])
        self.pool = self.library.kimi_pool_create(threads, pinned, spin_us)
        if not self.pool:
            raise RuntimeError('Native CPU kernel could not start its threads')

    def _check(self, status):
        if status:
            raise RuntimeError(f"Native CPU kernel failed: {_ERRORS.get(status, status)}")

    def softmax(self, q_latent, q_shared, scale):
        return NativeSoftmax(self, q_latent, q_shared, scale)

    def set_profile(self, enabled):
        """Reset the phase and per-thread timers, and turn them on or off."""
        self.library.kimi_set_profile(self.pool, int(enabled))

    def read_profile(self):
        values = (ctypes.c_uint64 * (3 + self.threads))()
        self.library.kimi_read_profile(self.pool, values)
        return dict(compute_ms=values[0]/1e6, fold_ms=values[1]/1e6, windows=values[2],
                    busy_ms=[value/1e6 for value in values[3:]])

    def close(self):
        self._active = None
        if self.pool:
            self.library.kimi_pool_destroy(self.pool)
            self.pool = None
