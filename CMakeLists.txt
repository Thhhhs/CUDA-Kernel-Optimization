cmake_minimum_required(VERSION 3.18)

set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA GPU architectures")

project(CudaKernelOptimization LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

file(GLOB_RECURSE examples CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

foreach(source IN LISTS examples)

    get_filename_component(target "${source}" NAME_WLE)

    add_executable("${target}" "${source}")

    target_include_directories("${target}" PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )

endforeach()