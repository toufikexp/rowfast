cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC FREE_THREADED src/core.cpp)
target_include_directories(_core PRIVATE src)
target_include_directories(_core SYSTEM PRIVATE ${Python_NumPy_INCLUDE_DIRS})

# nanobind optimizes modules for size; this one is all inner loops.
# Contracting a*b+c into one instruction would change the last bit.
if(MSVC)
  target_compile_options(_core PRIVATE /O2 /fp:precise)
else()
  target_compile_options(_core PRIVATE -O3 -ffp-contract=off)
endif()

install(TARGETS _core LIBRARY DESTINATION rowfast)
