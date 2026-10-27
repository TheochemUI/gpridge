# Device predict-product check. Invoke this file on its own:
#   snakemake -s workflow/gpu_product.smk --executor slurm --jobs 1
# The slurm executor submits the rule. This file is not an sbatch script.

configfile: "examples/gpu_predict_product/config.yaml"


rule gpu_predict_product:
    input:
        "../../gpr/linalg/SchemeIProduct.inl",
        "../../gpr/linalg/PredictProduct.cpp",
        "../../tests/gpr/linalg/PredictProductTest.cpp",
        "../../scripts/scheme_i_product.cu",
        "../../scripts/scheme_ii_native_product.cu",
        "../../scripts/emulated_product_host.c",
        "../../scripts/scheme_ii_product_host.c",
    output:
        "results/gpu-predict-product/gpu-product.log",
    resources:
        slurm_partition=config["partition"],
        gres=config["gres"],
        runtime=config["runtime_min"],
        mem_mb=config["mem_mb"],
        cpus_per_task=config["cpus_per_task"],
        tasks=1,
    params:
        prefix=config["prefix"],
        cuda=config["cuda"],
        kernel_float=config["kernel_float"],
        build=config["build"],
        repo=config["repo"],
        cpus=config["cpus_per_task"],
    shell:
        """
        set -euo pipefail
        export PATH="{params.prefix}/bin:{params.cuda}/bin:$PATH"
        export LD_LIBRARY_PATH="{params.prefix}/lib:{params.cuda}/lib64:${{LD_LIBRARY_PATH:-}}"
        export CC="{params.prefix}/bin/x86_64-conda-linux-gnu-cc"
        export CXX="{params.prefix}/bin/x86_64-conda-linux-gnu-c++"
        linkdir="{params.repo}/bench/elja/results/gpu-predict-product/compilers"
        mkdir -p "$linkdir"
        ln -sfn "$CC" "$linkdir/cc"
        ln -sfn "$CXX" "$linkdir/c++"
        export PATH="$linkdir:$PATH"
        ninja -C "{params.repo}/{params.build}" -j {params.cpus} tests/test_predict_product
        gcc="{params.prefix}/bin/x86_64-conda-linux-gnu-gcc"
        out="{params.repo}/bench/elja/results/gpu-predict-product"
        mkdir -p "$out"
        "$gcc" -shared -fPIC -O2 -pthread "{params.repo}/scripts/emulated_product_host.c" \\
            -I"{params.cuda}/include" -L"{params.cuda}/lib64" -lnvrtc \\
            -L"{params.cuda}/lib64/stubs" -lcuda -o "$out/libemulated_product.so"
        "$gcc" -shared -fPIC -O2 -pthread "{params.repo}/scripts/scheme_ii_product_host.c" \\
            -I"{params.cuda}/include" -L"{params.cuda}/lib64" -lnvrtc \\
            -L"{params.cuda}/lib64/stubs" -lcuda -o "$out/libscheme_ii_product.so"
        export GPR_EMULATED_PRODUCT_LIB="$out/libemulated_product.so"
        export GPR_KERNEL_FLOAT_LIB="$out/libscheme_ii_product.so"
        export SCHEME_I_SOURCE="{params.repo}/scripts/scheme_i_product.cu"
        export SCHEME_II_NATIVE_SOURCE="{params.repo}/scripts/scheme_ii_native_product.cu"
        export SCHEME_II_SOURCE="{params.repo}/gpr/linalg/scheme_ii_product.cu"
        export KERNEL_FLOAT_INCLUDE="{params.kernel_float}"
        export CUDA_INCLUDE="{params.cuda}/include"
        export LINALG_INCLUDE="{params.repo}/gpr/linalg"
        "{params.repo}/{params.build}/tests/test_predict_product" \\
            --gtest_filter=PredictProduct.DeviceModesKeepCancellationAndBinary64Exceptions:PredictProduct.SchemeIRawKeepsAWideExponentSpan:PredictProduct.EmptyKernelFloatBatchIsZero \\
            > "{output}"
        """
