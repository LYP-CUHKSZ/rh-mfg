"""Optional macOS acceleration for the Euler simulations."""

import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SOURCE = Path(__file__).with_suffix(".cpp")
BUILD = SOURCE.parents[1] / "build" / "native"
FLAGS = [
    "-O3",
    "-std=c++17",
    "-ffp-contract=off",
    "-Wno-deprecated-declarations",
    "-dynamiclib",
    "-framework",
    "Accelerate",
]


def build_library():
    """Use a content-addressed build so changing the kernel triggers recompilation."""
    digest = hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    library = BUILD / f"hub-{digest}.dylib"
    if not library.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as work:
            target = Path(work) / library.name
            subprocess.run(["clang++", *FLAGS, str(SOURCE), "-o", str(target)], check=True)
            target.replace(library)
    return library


def integrate(b, q, reward, initial, steps, stride, tail_start, h, cfg):
    """Return the sampled states and four policy diagnostics per initial population."""
    b, q, reward, initial = [
        np.ascontiguousarray(x, dtype=np.float64) for x in (b, q, reward, initial)
    ]
    n, batch = len(b), len(initial)
    if b.shape != (n,) or q.shape != (n, n) or reward.shape != (n,) or initial.shape != (batch, n):
        raise ValueError("Inconsistent kernel inputs")
    if not (
        n >= 2
        and batch
        and 0 < stride <= steps
        and steps % stride == 0
        and 0 <= tail_start <= steps + 1
        and max(steps, n * n, n * batch) < 2**30
    ):
        raise ValueError("Invalid trajectory dimensions or time grid")

    states = np.empty((steps // stride + 1, batch, n))
    metrics = np.empty((batch, 4))
    error = ctypes.create_string_buffer(512)
    function = ctypes.CDLL(str(build_library())).integrate
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = (
        [ctypes.c_int] * 5 + [ctypes.c_double] * 4 + [array] * 6 + [ctypes.c_char_p, ctypes.c_int]
    )
    function.restype = ctypes.c_int
    status = function(
        n,
        batch,
        steps,
        stride,
        tail_start,
        h,
        cfg["gamma"],
        cfg["tie_tol"],
        cfg["policy_feasibility_tolerance"],
        b,
        q,
        reward,
        initial,
        states,
        metrics,
        error,
        len(error),
    )
    if status:
        raise ArithmeticError(error.value.decode())
    return states, metrics
