cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA GPU architectures")
project(CudaKernelOptimization LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
set(CUTLASS_ROOT "$ENV{HOME}/cutlass" CACHE PATH "CUTLASS source directory")
enable_testing()

# Each driver includes its selected kernel. Compiling the kernel separately
# would miss the benchmark entry point and template instantiations.
function(add_benchmark target driver kernel)
    add_executable(${target} ${driver})
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(${target} PRIVATE CUDA::cublas)
    target_compile_options(${target} PRIVATE -lineinfo)
    if(ARGC GREATER 3)
        target_compile_definitions(${target} PRIVATE
            GEMM_FILE=kernels/${kernel}.cu GEMM_KERNEL=${ARGV3})
    endif()
    # Keep the previous per-file build targets working, including in IDEs.
    add_custom_target(${kernel} DEPENDS ${target})

    # The drivers write CSV files in their current directory.
    set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/smoke/${target}")
    file(MAKE_DIRECTORY "${test_dir}")
    add_test(NAME ${kernel} COMMAND ${target} 128 128 32)
    set_tests_properties(${kernel} PROPERTIES WORKING_DIRECTORY "${test_dir}")
endfunction()

# V1 and V13 have dedicated default entry points.
add_benchmark(V1 examples/benchmark_sgemm.cu sgemm_v1_native)
add_benchmark(V2 examples/benchmark_sgemm.cu sgemm_v2_block_tiling sgemm_block_tiling)
add_benchmark(V3 examples/benchmark_sgemm.cu sgemm_v3_thread_tiling sgemm_thread_tiling)
add_benchmark(V4 examples/benchmark_sgemm.cu sgemm_v4_float4 sgemm_float4)
add_benchmark(V5 examples/benchmark_sgemm.cu sgemm_v5_padding sgemm_bank_conflict)
add_benchmark(V6 examples/benchmark_sgemm.cu sgemm_v6_double_buffer sgemm_double_buffer)

add_benchmark(V7 examples/benchmark_hgemm.cu hgemm_v7_wmma gemm_wmma)
add_benchmark(V8 examples/benchmark_hgemm.cu hgemm_v8_mma gemm_mma)
add_benchmark(V9 examples/benchmark_hgemm.cu hgemm_v9_async gemm_async)
add_benchmark(V10 examples/benchmark_hgemm.cu hgemm_v10_swizzle gemm_swizzle)

if(EXISTS "${CUTLASS_ROOT}/include/cute/tensor.hpp")
    add_benchmark(gemm examples/benchmark_hgemm.cu hgemm_v11_CuTe gemm_CuTe)
    target_include_directories(gemm PRIVATE "${CUTLASS_ROOT}/include")
    add_custom_target(V11 DEPENDS gemm)
else()
    message(STATUS "Skipping gemm (V11): set -DCUTLASS_ROOT=/path/to/cutlass to enable CuTe")
endif()

add_benchmark(gemm_dispatch examples/benchmark_hgemm.cu hgemm_v12_small_M)
target_compile_definitions(gemm_dispatch PRIVATE GEMM_FILE=kernels/hgemm_v12_small_M.cu)
add_custom_target(V12 DEPENDS gemm_dispatch)
add_benchmark(swiglu examples/benchmark_swiglu.cu hgemm_v13_swiglu)
add_custom_target(V13 DEPENDS swiglu)
