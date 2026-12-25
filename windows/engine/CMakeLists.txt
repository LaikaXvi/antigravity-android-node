cmake_minimum_required(VERSION 3.22)
project(atmosphere_engine VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(AGY_CORE_SOURCES
    src/gguf.cpp
    src/tokenizer.cpp
    src/kernels.cpp
    src/simd_x86.cpp
    src/opencl_backend.cpp
    src/model.cpp
)

add_executable(atmosphere-engine
    ${AGY_CORE_SOURCES}
    src/main.cpp
)

target_include_directories(atmosphere-engine PRIVATE src)

option(AGY_PORTABLE "Build portable x86_64 binary without -march=native" ON)
option(AGY_BUILD_TESTS "Build atmosphere-engine unit tests" OFF)
option(AGY_STATIC_MINGW "Statically link GCC/libstdc++/winpthread runtime for standalone .exe" ON)

if(MSVC)
    target_compile_options(atmosphere-engine PRIVATE /O2 /fp:fast /W3 /wd4244 /wd4267 /wd4996)
    target_compile_definitions(atmosphere-engine PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    # Compile AVX2/FMA/F16C kernels only in simd_x86.cpp; guarded by runtime CPUID check.
    set_source_files_properties(src/simd_x86.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(atmosphere-engine PRIVATE
        -O3
        -march=armv8.2-a+fp16+dotprod
        -ffast-math
        -fno-finite-math-only
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    target_compile_definitions(atmosphere-engine PRIVATE AGY_ARM64_NEON=1)
else()
    if(AGY_PORTABLE OR WIN32)
        target_compile_options(atmosphere-engine PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -Wall
            -Wextra
            -Wno-unused-parameter
        )
    else()
        target_compile_options(atmosphere-engine PRIVATE
            -O3
            -march=native
            -ffast-math
            -fno-finite-math-only
            -Wall
            -Wextra
            -Wno-unused-parameter
        )
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(atmosphere-engine PRIVATE Threads::Threads)

if(WIN32)
    target_compile_definitions(atmosphere-engine PRIVATE _WIN32_WINNT=0x0602)
    target_link_libraries(atmosphere-engine PRIVATE ws2_32 psapi kernel32)
    if(MINGW AND AGY_STATIC_MINGW)
        target_link_options(atmosphere-engine PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
elseif(UNIX AND NOT APPLE)
    target_link_libraries(atmosphere-engine PRIVATE m dl)
endif()

if(AGY_BUILD_TESTS)
    enable_testing()

    add_executable(request_parse_test tests/request_parse_test.cpp)
    target_include_directories(request_parse_test PRIVATE src)
    add_test(NAME request_parse_test COMMAND request_parse_test)

    add_executable(tokenizer_test tests/tokenizer_test.cpp src/tokenizer.cpp src/gguf.cpp)
    target_include_directories(tokenizer_test PRIVATE src)
    if(WIN32)
        target_link_libraries(tokenizer_test PRIVATE psapi kernel32)
    endif()
    add_test(NAME tokenizer_test COMMAND tokenizer_test)

    add_executable(tq_kernel_test tests/tq_kernel_test.cpp src/kernels.cpp src/simd_x86.cpp src/gguf.cpp)
    target_include_directories(tq_kernel_test PRIVATE src)
    target_link_libraries(tq_kernel_test PRIVATE Threads::Threads)
    if(MSVC)
        set_source_files_properties(src/simd_x86.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    if(WIN32)
        target_link_libraries(tq_kernel_test PRIVATE psapi kernel32)
    endif()
    add_test(NAME tq_kernel_test COMMAND tq_kernel_test)

    add_executable(sampler_test tests/sampler_test.cpp)
    target_include_directories(sampler_test PRIVATE src)
    add_test(NAME sampler_test COMMAND sampler_test)
endif()
