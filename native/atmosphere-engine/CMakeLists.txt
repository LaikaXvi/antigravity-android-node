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

# Host-side unit tests (header-only logic: request parsing + speculation
# budget). DEFAULT OFF so the Android CI build is unchanged.
option(AGY_BUILD_TESTS "Build atmosphere-engine host unit tests" OFF)
if(AGY_BUILD_TESTS)
    enable_testing()
    add_executable(request_parse_test tests/request_parse_test.cpp)
    target_include_directories(request_parse_test PRIVATE src)
    add_test(NAME request_parse_test COMMAND request_parse_test)
    add_executable(tokenizer_test tests/tokenizer_test.cpp src/tokenizer.cpp src/gguf.cpp)
    target_include_directories(tokenizer_test PRIVATE src)
    add_test(NAME tokenizer_test COMMAND tokenizer_test)
    add_executable(tq_kernel_test tests/tq_kernel_test.cpp src/kernels.cpp src/gguf.cpp)
    target_include_directories(tq_kernel_test PRIVATE src)
    add_test(NAME tq_kernel_test COMMAND tq_kernel_test)
    add_executable(sampler_test tests/sampler_test.cpp)
    target_include_directories(sampler_test PRIVATE src)
    add_test(NAME sampler_test COMMAND sampler_test)
endif()
