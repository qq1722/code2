cmake_minimum_required(VERSION 3.18)

# 1. 定义项目和语言 (开启 C++ 和 CUDA)
project(MyProject LANGUAGES CXX CUDA)

# 2. 设置标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 3. 设置显卡架构
# all-major 会生成所有主流架构的代码，兼容性好但编译慢
# 如果你知道显卡型号，建议指定具体架构（例如 RTX3060填86，RTX4060填89）
set(CMAKE_CUDA_ARCHITECTURES all-major)

# 4. 查找源文件 (使用 CMAKE_CURRENT_SOURCE_DIR 确保在当前目录找)
file(GLOB_RECURSE SOURCES 
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cu"
)

# 5. 查找头文件
file(GLOB_RECURSE HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cuh"
)

# 6. 过滤掉 build 目录 (防止把构建生成的临时文件算进去)
foreach(source_file ${SOURCES})
    if(${source_file} MATCHES "/build/")
        list(REMOVE_ITEM SOURCES ${source_file})
    endif()
endforeach()

foreach(header_file ${HEADERS})
    if(${header_file} MATCHES "/build/")
        list(REMOVE_ITEM HEADERS ${header_file})
    endif()
endforeach()

# === 调试信息：打印一下找到了哪些文件，方便排查 ===
message(STATUS "Found Sources: ${SOURCES}")

# 7. !!! 关键步骤：创建可执行文件 !!!
if(NOT SOURCES)
    message(FATAL_ERROR "没有找到任何源文件！请检查代码后缀是否为 .cpp/.cu")
endif()

add_executable(MyProject ${SOURCES} ${HEADERS})

# 8. 设置包含路径
target_include_directories(MyProject PUBLIC 
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
# 9. 启用 OpenMP
find_package(OpenMP REQUIRED COMPONENTS CXX)
if(MSVC)
    # === 针对 Visual Studio 的修复补丁 ===
    
    # 1. 修复 C4819 警告：强制源码使用 UTF-8 编码
    target_compile_options(MyProject PRIVATE /utf-8)

    # 2. 修复 C7660 错误：启用 LLVM 版本的 OpenMP 以支持 max/min 规约
    # 使用生成器表达式确保该选项只传给 C++ 编译器，不传给 CUDA (nvcc)
    target_compile_options(MyProject PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/openmp:llvm>)
    
    # 注意：使用 /openmp:llvm 时，通常不需要链接 OpenMP::OpenMP_CXX (也就是 vcomp.lib)
    # 而是应该由编译器自动处理 libomp.lib。
    # 如果链接报错提示找不到符号，可能需要在 VS 安装器里勾选 "C++ Clang tools" 相关组件。
else()
    # 非 MSVC (Linux/GCC) 照常处理
    if(OpenMP_CXX_FOUND)
        target_link_libraries(MyProject PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

# 10. (可选) 链接常用的 CUDA 库，防止链接错误
# target_link_libraries(MyProject PRIVATE CUDA::cudart)