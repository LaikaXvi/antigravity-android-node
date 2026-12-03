cmake_minimum_required(VERSION 3.22.1)
project(ptyhelper C)

add_library(ptyhelper SHARED pty_helper.c)
target_link_libraries(ptyhelper log)
