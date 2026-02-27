import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def _get_cuda_arch_list():
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if arch:
        return arch
    return "8.9;9.0"


os.environ.setdefault("TORCH_CUDA_ARCH_LIST", _get_cuda_arch_list())

this_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(this_dir)
sage_csrc = os.path.join(root_dir, "3rdparty", "sage-attn", "csrc")

include_dirs = [
    os.path.join(root_dir, "sage_flashmask", "csrc"),
    sage_csrc,
]

sources = [
    os.path.join(root_dir, "sage_flashmask", "csrc", "flashmask_bindings.cpp"),
    os.path.join(root_dir, "sage_flashmask", "csrc", "flashmask_sm89.cu"),
    os.path.join(root_dir, "sage_flashmask", "csrc", "flashmask_sm90.cu"),
    os.path.join(sage_csrc, "fused", "fused.cu"),
]

extra_cuda_cflags = [
    "--use_fast_math",
    "--extra-device-vectorization",
    "-lineinfo",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-maxrregcount=128",
    "-DCUDA_BF16_SUPPORT",
    "-DCUDA_FP8_SUPPORT",
]

setup(
    name="sage_flashmask",
    version="0.0.1",
    ext_modules=[
        CUDAExtension(
            name="sage_flashmask._flashmask_cuda",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"] + extra_cuda_cflags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
