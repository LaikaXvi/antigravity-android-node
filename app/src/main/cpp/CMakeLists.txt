cmake_minimum_required(VERSION 3.22.1)
project(antigravity_native C)

add_library(ptyhelper SHARED pty_helper.c)
target_link_libraries(ptyhelper log)

# Native PIE executable named libpy3.so so Android packages it into nativeLibraryDir
add_executable(py3 py_launcher.c)
set_target_properties(py3 PROPERTIES
    OUTPUT_NAME "py3"
    PREFIX "lib"
    SUFFIX ".so"
)
target_link_libraries(py3 dl)
target_link_options(py3 PRIVATE -pie)
