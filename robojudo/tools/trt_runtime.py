"""Self-contained TensorRT GPU runtime for onboard Jetson Orin (Tegra iGPU) and x86_64 CUDA machines.

Why this module exists:
On Unitree G1 PC2 (Jetson Orin NX, JetPack 6 / L4T R36.x), Python 3.11 Conda environments typically carry CPU-only
PyTorch wheels (``torch.cuda.is_available() == False``) while the system provides native CUDA (``/usr/local/cuda``) and
TensorRT 10 C++ libraries (``libnvinfer.so``, ``libnvonnxparser.so``, ``NvInfer.h``). Running closed-loop policies such
as ``mirrorman_mimicnow`` concurrently with the 50 Hz ``G1ImuNetOdometry`` neural trajectory estimator on ARM CPU can
exceed the 20 ms (50 Hz) real-time control budget (~25 ms/step), whereas running on the Jetson Orin GPU via TensorRT
IEEE-FP32 takes ~0.6-1.2 ms per network (~5.5 ms full control step with 0 frame drops).

This module provides two interchangeable GPU backends behind one ``TRTRunner`` interface:
  1. Native C++ ``libtrt_runner.so`` (auto-compiled once with ``g++`` against ``libnvinfer`` + ``libnvonnxparser`` +
     ``libcudart``, cached in ``~/.cache/rgb2sm/``, loaded via ``ctypes`` -- works in any Python version even with
     CPU-only PyTorch and without the Python ``onnx`` package).
  2. Python ``tensorrt`` + ``torch.cuda`` fallback (for x86_64 Conda environments where TensorRT is pip-installed
     without system C++ headers).

Compiled ``.engine`` plans are keyed by ``<name>_<sha16>_<trt_device_tag>_<fp16|fp32_ieee>.engine`` in ``$MIRRORMAN_CACHE``
(default ``~/.cache/rgb2sm/``). Set ``MIRRORMAN_TRT=0`` (or ``off`` / ``cpu``) to force pure CPU execution, or
``MIRRORMAN_TRT=1`` to force TensorRT GPU execution on x86_64 machines as well.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
import hashlib
import logging
import os
import platform
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

_CPP_SOURCE = r"""
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "[TRT-Runner] %s\n", msg);
        }
    }
} gLogger;

size_t dtypeSize(nvinfer1::DataType dt) {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kINT8:  return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kBOOL:  return 1;
        case nvinfer1::DataType::kUINT8: return 1;
        case nvinfer1::DataType::kINT64: return 8;
        default: return 4;
    }
}

int dtypeCode(nvinfer1::DataType dt) {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT: return 0;
        case nvinfer1::DataType::kHALF:  return 1;
        case nvinfer1::DataType::kINT8:  return 2;
        case nvinfer1::DataType::kINT32: return 3;
        case nvinfer1::DataType::kBOOL:  return 4;
        case nvinfer1::DataType::kUINT8: return 5;
        case nvinfer1::DataType::kINT64: return 6;
        default: return 0;
    }
}

struct Binding {
    std::string name;
    bool is_input;
    int dtype_code;
    size_t nbytes;
    void* d_ptr;
};

struct RunnerHandle {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    std::vector<Binding> bindings;
    std::mutex mtx;

    ~RunnerHandle() {
        cudaSetDevice(0);
        for (auto& b : bindings) {
            if (b.d_ptr) {
                cudaFree(b.d_ptr);
                b.d_ptr = nullptr;
            }
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

}  // namespace

extern "C" {

int trt_device_info(char* out_buf, int buf_len) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return 0;
    }
    std::string gname(prop.name);
    for (char& c : gname) {
        if (c == ' ' || c == '/' || c == '\\' || c == ':') c = '_';
    }
    int ver = getInferLibVersion();
    std::snprintf(out_buf, static_cast<size_t>(buf_len), "trt%d_%s", ver, gname.c_str());
    return 1;
}

int trt_build_engine(const char* onnx_path, const char* engine_path, int use_fp16) {
    if (cudaSetDevice(0) != cudaSuccess) return -1;

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(gLogger));
    if (!builder) return -2;

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) return -3;

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, gLogger));
    if (!parser) return -4;

    if (!parser->parseFromFile(onnx_path, static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        return -5;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) return -6;
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    if (use_fp16 && builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    } else {
        config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    }

    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan || plan->size() == 0) return -7;

    std::ofstream ofs(engine_path, std::ios::binary);
    if (!ofs) return -8;
    ofs.write(reinterpret_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    ofs.close();
    return ofs.good() ? 0 : -9;
}

void* trt_load_engine(const char* engine_path) {
    if (cudaSetDevice(0) != cudaSuccess) return nullptr;

    std::ifstream ifs(engine_path, std::ios::binary | std::ios::ate);
    if (!ifs) return nullptr;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return nullptr;
    ifs.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(sz));
    if (!ifs.read(buf.data(), sz)) return nullptr;

    auto h = std::make_unique<RunnerHandle>();
    h->runtime.reset(nvinfer1::createInferRuntime(gLogger));
    if (!h->runtime) return nullptr;

    h->engine.reset(h->runtime->deserializeCudaEngine(buf.data(), buf.size()));
    if (!h->engine) return nullptr;

    h->context.reset(h->engine->createExecutionContext());
    if (!h->context) return nullptr;

    if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return nullptr;
    }

    int nb = h->engine->getNbIOTensors();
    h->bindings.reserve(static_cast<size_t>(nb));
    for (int i = 0; i < nb; ++i) {
        const char* name = h->engine->getIOTensorName(i);
        auto mode = h->engine->getTensorIOMode(name);
        auto dims = h->engine->getTensorShape(name);
        auto dtype = h->engine->getTensorDataType(name);
        size_t vol = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            if (dims.d[d] <= 0) return nullptr;
            vol *= static_cast<size_t>(dims.d[d]);
        }
        size_t nbytes = vol * dtypeSize(dtype);
        void* d_ptr = nullptr;
        if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) return nullptr;
        if (!h->context->setTensorAddress(name, d_ptr)) {
            cudaFree(d_ptr);
            return nullptr;
        }
        h->bindings.push_back(Binding{
            std::string(name),
            mode == nvinfer1::TensorIOMode::kINPUT,
            dtypeCode(dtype),
            nbytes,
            d_ptr
        });
    }
    return h.release();
}

void trt_destroy(void* handle) {
    if (handle) {
        delete static_cast<RunnerHandle*>(handle);
    }
}

int trt_num_bindings(void* handle) {
    if (!handle) return 0;
    return static_cast<int>(static_cast<RunnerHandle*>(handle)->bindings.size());
}

const char* trt_binding_name(void* handle, int idx) {
    auto* h = static_cast<RunnerHandle*>(handle);
    return h->bindings[static_cast<size_t>(idx)].name.c_str();
}

int trt_binding_is_input(void* handle, int idx) {
    auto* h = static_cast<RunnerHandle*>(handle);
    return h->bindings[static_cast<size_t>(idx)].is_input ? 1 : 0;
}

int trt_binding_dtype(void* handle, int idx) {
    auto* h = static_cast<RunnerHandle*>(handle);
    return h->bindings[static_cast<size_t>(idx)].dtype_code;
}

size_t trt_binding_nbytes(void* handle, int idx) {
    auto* h = static_cast<RunnerHandle*>(handle);
    return h->bindings[static_cast<size_t>(idx)].nbytes;
}

int trt_run(void* handle, void** host_ptrs, int num_ptrs) {
    if (!handle) return -1;
    auto* h = static_cast<RunnerHandle*>(handle);
    if (num_ptrs != static_cast<int>(h->bindings.size())) return -2;

    std::lock_guard<std::mutex> lock(h->mtx);
    if (cudaSetDevice(0) != cudaSuccess) return -3;

    for (size_t i = 0; i < h->bindings.size(); ++i) {
        const auto& b = h->bindings[i];
        if (b.is_input) {
            if (cudaMemcpyAsync(b.d_ptr, host_ptrs[i], b.nbytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
                return -4;
            }
        }
    }
    if (!h->context->enqueueV3(h->stream)) {
        return -5;
    }
    for (size_t i = 0; i < h->bindings.size(); ++i) {
        const auto& b = h->bindings[i];
        if (!b.is_input) {
            if (cudaMemcpyAsync(host_ptrs[i], b.d_ptr, b.nbytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) {
                return -6;
            }
        }
    }
    if (cudaStreamSynchronize(h->stream) != cudaSuccess) {
        return -7;
    }
    return 0;
}

}  // extern "C"
"""

_INIT_LOCK = threading.Lock()
_BACKEND_STATE: dict | None = None


def _trt_env_mode() -> str:
    return (os.environ.get("MIRRORMAN_TRT") or os.environ.get("ROBOJUDO_TRT") or "auto").strip().lower()


def cache_dir() -> Path:
    d = Path(
        os.environ.get("MIRRORMAN_CACHE")
        or os.environ.get("RGB2SM_CACHE")
        or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "rgb2sm")
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def trt_enabled_by_env() -> bool:
    return _trt_env_mode() not in ("0", "off", "false", "no", "none", "cpu")


def should_use_trt(device: str = "auto") -> bool:
    """Whether to accelerate robot-side policy / odometry inference with TensorRT GPU.

    - MIRRORMAN_TRT=0/off/none/cpu: disabled (pure CPU PyTorch execution).
    - MIRRORMAN_TRT=1/on/fp32/fp16: enabled whenever TensorRT GPU backend is available.
    - MIRRORMAN_TRT=auto (default): enabled automatically on aarch64 onboard computers (Unitree G1 PC2 Jetson Orin)
      or when ``device`` requests ``auto`` / ``cuda``.
    """
    v = _trt_env_mode()
    if v in ("0", "off", "false", "no", "none", "cpu"):
        return False
    if not trt_available():
        return False
    if v in ("1", "on", "true", "yes", "fp32", "fp16"):
        return True
    arch = platform.machine().lower()
    dev = str(device).lower()
    return arch.startswith("aarch64") or dev.startswith("cuda") or dev == "auto"


def file_sha16(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _try_compile_cpp_backend() -> dict | None:
    arch = platform.machine()
    inc_candidates = [
        f"/usr/include/{arch}-linux-gnu",
        "/usr/include",
        "/usr/local/cuda/include",
    ] + sorted(str(p / "include") for p in Path("/usr/local").glob("cuda-*") if (p / "include").is_dir())
    lib_candidates = [
        f"/usr/lib/{arch}-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/aarch64-linux/lib",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ] + sorted(str(p / "lib64") for p in Path("/usr/local").glob("cuda-*") if (p / "lib64").is_dir())

    has_nvinfer = any((Path(d) / "NvInfer.h").is_file() for d in inc_candidates)
    has_onnxp = any((Path(d) / "NvOnnxParser.h").is_file() for d in inc_candidates)
    has_cudart = any((Path(d) / "cuda_runtime_api.h").is_file() for d in inc_candidates)
    if not (has_nvinfer and has_onnxp and has_cudart):
        return None

    src_sha = hashlib.sha256(_CPP_SOURCE.encode()).hexdigest()[:12]
    so_path = cache_dir() / f"libtrt_runner_{arch}_{src_sha}.so"
    if not so_path.is_file():
        inc_flags = [f"-I{d}" for d in dict.fromkeys(inc_candidates) if Path(d).is_dir()]
        lib_dirs = [d for d in dict.fromkeys(lib_candidates) if Path(d).is_dir()]
        lib_flags = [f"-L{d}" for d in lib_dirs] + [f"-Wl,-rpath,{d}" for d in lib_dirs]
        with tempfile.TemporaryDirectory(dir=str(cache_dir())) as tmp:
            cpp_file = Path(tmp) / "trt_runner.cpp"
            tmp_so = Path(tmp) / "libtrt_runner.so"
            cpp_file.write_text(_CPP_SOURCE)
            cmd = [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(cpp_file),
                *inc_flags,
                *lib_flags,
                "-lnvinfer",
                "-lnvonnxparser",
                "-lcudart",
                "-lpthread",
                "-o",
                str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not tmp_so.is_file():
                logger.warning(f"[TRT] g++ build of libtrt_runner.so failed: {res.stderr.strip()[:300]}")
                return None
            os.replace(tmp_so, so_path)

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.trt_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.trt_device_info.restype = ctypes.c_int
        lib.trt_build_engine.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.trt_build_engine.restype = ctypes.c_int
        lib.trt_load_engine.argtypes = [ctypes.c_char_p]
        lib.trt_load_engine.restype = ctypes.c_void_p
        lib.trt_destroy.argtypes = [ctypes.c_void_p]
        lib.trt_destroy.restype = None
        lib.trt_num_bindings.argtypes = [ctypes.c_void_p]
        lib.trt_num_bindings.restype = ctypes.c_int
        lib.trt_binding_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.trt_binding_name.restype = ctypes.c_char_p
        lib.trt_binding_is_input.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.trt_binding_is_input.restype = ctypes.c_int
        lib.trt_binding_dtype.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.trt_binding_dtype.restype = ctypes.c_int
        lib.trt_binding_nbytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.trt_binding_nbytes.restype = ctypes.c_size_t
        lib.trt_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.trt_run.restype = ctypes.c_int

        buf = ctypes.create_string_buffer(256)
        if lib.trt_device_info(buf, 256) != 1:
            return None
        tag = buf.value.decode("utf-8", errors="replace")
        return {"kind": "cpp", "lib": lib, "tag": tag}
    except Exception as exc:
        logger.warning(f"[TRT] Failed to initialize libtrt_runner.so: {exc}")
        return None


def _try_python_trt_backend() -> dict | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        import tensorrt as trt

        gpu = torch.cuda.get_device_name(0).replace(" ", "_").replace("/", "_")
        return {"kind": "py_trt", "trt": trt, "torch": torch, "tag": f"pytrt{trt.__version__}_{gpu}"}
    except Exception:
        return None


def _get_backend() -> dict | None:
    global _BACKEND_STATE
    if not trt_enabled_by_env():
        return None
    with _INIT_LOCK:
        if _BACKEND_STATE is None:
            b = _try_compile_cpp_backend()
            if b is None:
                b = _try_python_trt_backend()
            _BACKEND_STATE = b if b is not None else {"kind": "none"}
        return None if _BACKEND_STATE["kind"] == "none" else _BACKEND_STATE


def trt_available() -> bool:
    return _get_backend() is not None


def trt_device_tag() -> str | None:
    b = _get_backend()
    return None if b is None else str(b["tag"])


_NP_DTYPES: dict[int, type] = {
    0: np.float32,
    1: np.float16,
    2: np.int8,
    3: np.int32,
    4: np.bool_,
    5: np.uint8,
    6: np.int64,
}


class TRTRunner:
    """Thread-safe static-shape TensorRT execution wrapper on typed numpy inputs/outputs."""

    def __init__(self, engine_path: Path, output_shapes: dict[str, tuple[int, ...]]):
        b = _get_backend()
        if b is None:
            raise RuntimeError("TensorRT GPU backend is not available")
        self.kind = b["kind"]
        self.engine_path = Path(engine_path)
        self.output_shapes = dict(output_shapes)
        self._lock = threading.Lock()
        self._handle = None

        if self.kind == "cpp":
            self._lib = b["lib"]
            handle = self._lib.trt_load_engine(str(self.engine_path).encode())
            if not handle:
                raise RuntimeError(f"[TRT] Failed to load engine {self.engine_path}")
            self._handle = ctypes.c_void_p(handle)
            nb = self._lib.trt_num_bindings(self._handle)
            self._bindings: list[tuple[str, bool, int, type]] = []
            for i in range(nb):
                name = self._lib.trt_binding_name(self._handle, i).decode()
                is_in = bool(self._lib.trt_binding_is_input(self._handle, i))
                dcode = int(self._lib.trt_binding_dtype(self._handle, i))
                nbytes = int(self._lib.trt_binding_nbytes(self._handle, i))
                self._bindings.append((name, is_in, nbytes, _NP_DTYPES.get(dcode, np.float32)))
            self._ptr_arr_type = ctypes.c_void_p * nb
            self._out_bufs = {
                name: np.empty(self.output_shapes[name], dtype=np_dt)
                for name, is_in, _, np_dt in self._bindings
                if not is_in
            }
            for name, is_in, nbytes, _ in self._bindings:
                if not is_in and self._out_bufs[name].nbytes != nbytes:
                    raise RuntimeError(f"[TRT] Output {name} byte mismatch: expected {nbytes}, got {self._out_bufs[name].nbytes}")
        else:
            trt = b["trt"]
            torch = b["torch"]
            self._torch = torch
            trt_dtype_map = {
                trt.float32: (torch.float32, np.float32),
                trt.float16: (torch.float16, np.float16),
                trt.int8: (torch.int8, np.int8),
                trt.int32: (torch.int32, np.int32),
                trt.bool: (torch.bool, np.bool_),
                trt.uint8: (torch.uint8, np.uint8),
                trt.int64: (torch.int64, np.int64),
            }
            runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
            self._engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if self._engine is None:
                raise RuntimeError(f"[TRT] Failed to deserialize engine {self.engine_path}")
            self._ctx = self._engine.create_execution_context()
            self._stream = torch.cuda.Stream()
            names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
            self._in_names = [n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            self._out_names = [n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
            self._in_np_dtypes = {
                n: trt_dtype_map.get(self._engine.get_tensor_dtype(n), (torch.float32, np.float32))[1]
                for n in self._in_names
            }
            self._d_in = {
                n: torch.empty(
                    tuple(self._engine.get_tensor_shape(n)),
                    dtype=trt_dtype_map.get(self._engine.get_tensor_dtype(n), (torch.float32, np.float32))[0],
                    device="cuda",
                )
                for n in self._in_names
            }
            self._d_out = {
                n: torch.empty(
                    tuple(self._engine.get_tensor_shape(n)),
                    dtype=trt_dtype_map.get(self._engine.get_tensor_dtype(n), (torch.float32, np.float32))[0],
                    device="cuda",
                )
                for n in self._out_names
            }
            for n, t in {**self._d_in, **self._d_out}.items():
                self._ctx.set_tensor_address(n, t.data_ptr())

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.kind == "cpp":
            with self._lock:
                keep_alive = []
                ptrs = self._ptr_arr_type()
                for i, (name, is_in, nbytes, np_dt) in enumerate(self._bindings):
                    if is_in:
                        arr = np.ascontiguousarray(feeds[name], dtype=np_dt)
                        if arr.nbytes != nbytes:
                            raise ValueError(f"[TRT] Input {name} expected {nbytes} bytes, got {arr.nbytes}")
                        keep_alive.append(arr)
                        ptrs[i] = arr.ctypes.data
                    else:
                        ptrs[i] = self._out_bufs[name].ctypes.data
                rc = self._lib.trt_run(self._handle, ptrs, len(self._bindings))
                if rc != 0:
                    raise RuntimeError(f"[TRT] trt_run failed with code {rc}")
                return {k: v.copy() for k, v in self._out_bufs.items()}

        torch = self._torch
        with self._lock:
            with torch.cuda.stream(self._stream):
                for n in self._in_names:
                    arr = np.ascontiguousarray(feeds[n], dtype=self._in_np_dtypes[n])
                    self._d_in[n].copy_(torch.from_numpy(arr), non_blocking=False)
                self._ctx.execute_async_v3(self._stream.cuda_stream)
            self._stream.synchronize()
            return {n: self._d_out[n].cpu().numpy().copy() for n in self._out_names}

    def close(self) -> None:
        if self.kind == "cpp" and self._handle is not None:
            self._lib.trt_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


@contextmanager
def _allow_torchscript_onnx_without_onnx_pkg():
    """PyTorch 2.9 C++ graph._export_onnx already produces complete serialized ONNX bytes; _add_onnxscript_fn only
    needs the python 'onnx' package when custom onnxscript opsets are used."""
    try:
        import onnx  # noqa: F401

        yield
        return
    except ImportError:
        pass
    try:
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    except Exception:
        yield
        return
    orig = getattr(onnx_proto_utils, "_add_onnxscript_fn", None)
    if orig is None:
        yield
        return
    onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes if not custom_opsets else orig(model_bytes, custom_opsets)
    try:
        yield
    finally:
        onnx_proto_utils._add_onnxscript_fn = orig


def build_or_load_trt_runner(
    cache_prefix: str,
    weights_sha: str,
    export_onnx_fn: Callable[[Path], None],
    output_shapes: dict[str, tuple[int, ...]],
    fp16: bool | None = None,
) -> TRTRunner | None:
    """Build (on first use) or load a cached TensorRT GPU runner; returns None if TensorRT GPU is unavailable."""
    b = _get_backend()
    if b is None:
        return None

    env_mode = _trt_env_mode()
    if env_mode == "fp16":
        use_fp16 = True
    elif env_mode == "fp32":
        use_fp16 = False
    else:
        use_fp16 = False if fp16 is None else bool(fp16)

    prec = "fp16" if use_fp16 else "fp32_ieee"
    engine_path = cache_dir() / f"{cache_prefix}_{weights_sha}_{b['tag']}_{prec}.engine"

    if not engine_path.is_file():
        logger.info(f"[TRT] Building {prec.upper()} GPU engine {engine_path.name} (first run on this GPU, cached afterwards)...")
        with tempfile.TemporaryDirectory(dir=str(cache_dir())) as tmp:
            onnx_path = Path(tmp) / f"{cache_prefix}.onnx"
            tmp_engine = Path(tmp) / f"{cache_prefix}.engine"
            with _allow_torchscript_onnx_without_onnx_pkg():
                export_onnx_fn(onnx_path)
            if b["kind"] == "cpp":
                rc = b["lib"].trt_build_engine(str(onnx_path).encode(), str(tmp_engine).encode(), 1 if use_fp16 else 0)
                if rc != 0 or not tmp_engine.is_file():
                    logger.warning(f"[TRT] Engine build failed for {cache_prefix} (rc={rc}); falling back to CPU")
                    return None
            else:
                trt = b["trt"]
                tlog = trt.Logger(trt.Logger.ERROR)
                builder = trt.Builder(tlog)
                net = builder.create_network(0)
                parser = trt.OnnxParser(net, tlog)
                if not parser.parse_from_file(str(onnx_path)):
                    errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                    logger.warning(f"[TRT] ONNX parse failed for {cache_prefix}: {errs[:300]}")
                    return None
                cfg = builder.create_builder_config()
                cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
                if use_fp16 and builder.platform_has_fast_fp16:
                    cfg.set_flag(trt.BuilderFlag.FP16)
                elif hasattr(trt.BuilderFlag, "TF32"):
                    cfg.clear_flag(trt.BuilderFlag.TF32)
                plan = builder.build_serialized_network(net, cfg)
                if plan is None:
                    logger.warning(f"[TRT] Engine build returned None for {cache_prefix}")
                    return None
                tmp_engine.write_bytes(bytes(plan))
            os.replace(tmp_engine, engine_path)
        logger.info(f"[TRT] Built GPU engine {engine_path.name} ({engine_path.stat().st_size / 1e6:.1f} MB)")

    try:
        runner = TRTRunner(engine_path, output_shapes=output_shapes)
        return runner
    except Exception as exc:
        logger.warning(f"[TRT] Failed to load {engine_path}: {exc}; falling back to CPU")
        return None
