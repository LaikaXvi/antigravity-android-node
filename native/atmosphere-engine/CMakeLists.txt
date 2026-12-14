cmake_minimum_required(VERSION 3.22)
project(atmosphere_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(atmosphere-engine
    src/gguf.cpp
    src/tokenizer.cpp
    src/kernels.cpp
    src/opencl_backend.cpp
    src/model.cpp
    src/main.cpp
)

target_include_directories(atmosphere-engine PRIVATE src)

option(AGY_PORTABLE "Build portable binary without -march=native" OFF)

if(ANDROID OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(atmosphere-engine PRIVATE
        -O3
        -flto=thin
        -march=armv8.2-a+fp16+dotprod
        -ffast-math
        -fno-finite-math-only
        -fomit-frame-pointer
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    target_link_options(atmosphere-engine PRIVATE -flto=thin)
    target_compile_definitions(atmosphere-engine PRIVATE AGY_ARM64_NEON=1)
else()
    if(AGY_PORTABLE)
        target_compile_options(atmosphere-engine PRIVATE -O3 -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter)
    else()
        target_compile_options(atmosphere-engine PRIVATE -O3 -march=native -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(atmosphere-engine PRIVATE Threads::Threads)
if(ANDROID)
    target_link_libraries(atmosphere-engine PRIVATE m dl)
endif()
