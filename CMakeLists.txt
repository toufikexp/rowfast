cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Link the Microsoft C++ library statically, so that the module neither needs
# the redistributable installed nor picks up whichever msvcp140.dll the process
# loaded first.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC FREE_THREADED src/core.cpp)
target_include_directories(_core PRIVATE src)
target_include_directories(_core SYSTEM PRIVATE ${Python_NumPy_INCLUDE_DIRS})

# nanobind optimizes modules for size; this one is all inner loops.
# Contracting a*b+c into one instruction would change the last bit.
if(MSVC)
  target_compile_options(_core PRIVATE /O2 /fp:precise)
  # The C library stays dynamic: exp must be the system's, as in SciPy.
  target_link_options(_core PRIVATE
    "$<$<CONFIG:Release>:/NODEFAULTLIB:libucrt.lib;/DEFAULTLIB:ucrt.lib>")
else()
  target_compile_options(_core PRIVATE -O3 -ffp-contract=off)
endif()

if(APPLE)
  # The interpreter provides the CPython symbols at load time; nanobind's own
  # list does not name every one the core uses.
  target_link_options(_core PRIVATE "LINKER:-undefined,dynamic_lookup")
endif()

install(TARGETS _core LIBRARY DESTINATION rowfast)
