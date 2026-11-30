"""Run NumPy inference in an isolated process with a single shared request slot."""

import mmap
import os
import select
import struct
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np

from qtris.survival.model import (
    CANDIDATE_CAPACITY,
    CANDIDATE_INPUTS,
    INPUT_SPECS,
    CandidateForecast,
    load_numpy,
    predict_numpy,
)

_OUTPUT_FIELDS = ("risk", "activation", "productive")
_RANKING_FIELDS = (*_OUTPUT_FIELDS, "ranking_logits")
_OUTPUT_SPECS = {
    field: ((1, CANDIDATE_CAPACITY), np.float32) for field in _RANKING_FIELDS
}
_REQUEST = struct.Struct("<QH")
_RESPONSE = struct.Struct("<Q")
_READY = b"\x01"
_RANKING_READY = b"\x02"


def _layout(specs, offset=0):
    layout = {}
    for name, (shape, dtype) in specs.items():
        dtype = np.dtype(dtype)
        offset += -offset % dtype.alignment
        layout[name] = (shape, dtype, offset)
        offset += int(np.prod(shape)) * dtype.itemsize
    return layout, offset


_INPUT_LAYOUT, _OUTPUT_OFFSET = _layout(INPUT_SPECS)
_OUTPUT_LAYOUT, _SIZE = _layout(_OUTPUT_SPECS, _OUTPUT_OFFSET)


def _views(mapping, layout):
    return {
        name: np.ndarray(shape, dtype=dtype, buffer=mapping, offset=offset)
        for name, (shape, dtype, offset) in layout.items()
    }


def _input_slice(inputs, count):
    return {
        name: array[:, :count] if name in CANDIDATE_INPUTS else array
        for name, array in inputs.items()
    }


class InferenceWorker:
    """Score one request at a time and discard results that arrive past its deadline."""

    def __init__(self, export_path):
        self._process = None
        self._request_id = None
        self._serial = 0
        self._count = 0
        self._inputs = {}
        self._outputs = {}
        try:
            env = dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            with TemporaryFile(dir="/tmp") as shared:
                shared.truncate(_SIZE)
                fd = shared.fileno()
                self._mapping = mmap.mmap(fd, _SIZE)
                self._inputs = _views(self._mapping, _INPUT_LAYOUT)
                self._outputs = _views(self._mapping, _OUTPUT_LAYOUT)
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "qtris.survival.worker",
                        str(export_path),
                        str(fd),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                    pass_fds=(fd,),
                    env=env,
                )
            self._input_pipe = self._process.stdin.fileno()
            self._output_pipe = self._process.stdout.fileno()
            os.set_blocking(self._input_pipe, False)
            os.set_blocking(self._output_pipe, False)
            ready, _, _ = select.select((self._output_pipe,), (), (), 15)
            status = os.read(self._output_pipe, 1) if ready else None
            if status not in (_READY, _RANKING_READY):
                raise RuntimeError("Survival inference worker failed to start")
            self.ranking = status == _RANKING_READY
            self._fields = _RANKING_FIELDS if self.ranking else _OUTPUT_FIELDS
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _receive(self):
        try:
            response = os.read(self._output_pipe, _RESPONSE.size)
        except BlockingIOError:
            return None
        if len(response) != _RESPONSE.size:
            return None
        return _RESPONSE.unpack(response)[0]

    def submit(self, inputs):
        """Submit one candidate batch if the request slot is free."""
        if self._process is None or self._process.poll() is not None:
            return None
        if self._request_id is not None:
            if self._receive() != self._request_id:
                return None
            self._request_id = None
        mask = inputs["mask"]
        if (
            mask.ndim != 2
            or mask.dtype != np.bool_
            or mask.shape[0] != 1
            or mask.shape[1] > CANDIDATE_CAPACITY
        ):
            raise ValueError("Invalid worker candidate mask")
        valid = np.flatnonzero(mask[0])
        if not len(valid):
            return None
        count = int(valid[-1]) + 1
        for name, (shape, dtype) in INPUT_SPECS.items():
            source = inputs[name]
            expected = shape
            if name in CANDIDATE_INPUTS:
                expected = (1, mask.shape[1], *shape[2:])
            if source.shape != expected or source.dtype != dtype:
                raise ValueError(f"Invalid worker input {name}")
        for name, destination in _input_slice(self._inputs, count).items():
            source = inputs[name]
            np.copyto(
                destination, source[:, :count] if name in CANDIDATE_INPUTS else source
            )
        self._serial += 1
        try:
            os.write(self._input_pipe, _REQUEST.pack(self._serial, count))
        except (BlockingIOError, BrokenPipeError):
            return None
        self._request_id = self._serial
        self._count = count
        return self._request_id

    def poll(self, request_id):
        """Return a completed result for the matching request without blocking."""
        if self._request_id is None or request_id != self._request_id:
            return None
        if self._receive() != request_id:
            return None
        self._request_id = None
        result = [self._outputs[name][0, : self._count].copy() for name in self._fields]
        fields = result[-1:] if self.ranking else result
        if any(not np.isfinite(field).all() for field in fields):
            return None
        return CandidateForecast(*result)

    def predict(self, inputs, deadline):
        """Wait for one forecast only until the absolute performance-counter deadline."""
        if perf_counter() >= deadline:
            return None
        request_id = self.submit(inputs)
        remaining = deadline - perf_counter()
        if request_id is None or remaining <= 0:
            return None
        ready, _, _ = select.select((self._output_pipe,), (), (), remaining)
        if not ready or perf_counter() >= deadline:
            return None
        forecast = self.poll(request_id)
        return forecast if perf_counter() < deadline else None

    def close(self):
        """Release the worker and shared memory outside a controller decision."""
        process, self._process = self._process, None
        self._request_id = None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()
        if hasattr(self, "_mapping"):
            self._inputs.clear()
            self._outputs.clear()
            self._mapping.close()
            del self._mapping


def _serve(export_path, fd):
    model = load_numpy(export_path)
    fields = _RANKING_FIELDS if model.manifest.ranking else _OUTPUT_FIELDS
    with mmap.mmap(fd, _SIZE) as mapping:
        os.close(fd)
        inputs = _views(mapping, _INPUT_LAYOUT)
        outputs = _views(mapping, _OUTPUT_LAYOUT)
        stdout = sys.stdout.fileno()
        predict_numpy(model, _input_slice(inputs, CANDIDATE_CAPACITY))
        os.write(stdout, _RANKING_READY if model.manifest.ranking else _READY)
        while request := sys.stdin.buffer.read(_REQUEST.size):
            request_id, count = _REQUEST.unpack(request)
            values = predict_numpy(model, _input_slice(inputs, count))
            for name in fields:
                outputs[name][:, :count] = values[name]
            os.write(stdout, _RESPONSE.pack(request_id))
        inputs.clear()
        outputs.clear()


if __name__ == "__main__":
    _serve(sys.argv[1], int(sys.argv[2]))
