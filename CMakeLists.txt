# CMake 最低版本
cmake_minimum_required(VERSION 3.18)

# GPU 架构，RTX 4060 Laptop
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA GPU architectures")

# 项目名称，启用 C++ 和 CUDA
project(CudaKernelOptimization LANGUAGES CXX CUDA)

# 使用 C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 使用 CUDA C++17
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 自动查找 kernels 目录下所有 .cu 文件
file(GLOB_RECURSE examples CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

# 遍历所有 .cu 文件
foreach(source IN LISTS examples)

    # 获取不带扩展名的文件名
    get_filename_component(target "${source}" NAME_WLE)

    # 为每个文件生成独立的可执行程序
    add_executable("${target}" "${source}")

    # 添加公共头文件目录
    target_include_directories("${target}" PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )

endforeach()