cmake_minimum_required(VERSION 3.0)
project("DGTest")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# Note: Assumes that MPI & MFEM have been built & installed separately
find_package(MPI REQUIRED)
find_package(mfem REQUIRED NAMES MFEM)

# Simple test of evaluating DG shape functions & their gradients
add_executable(dgtest dgtest.cpp)

include_directories(${MPI_CXX_INCLUDE_PATH})
include_directories(${MFEM_INCLUDE_DIRS})

# Set libraries used by all executables
set(LIBS ${MPI_CXX_LIBRARIES} ${MFEM_LIBRARIES})

target_link_libraries(dgtest ${LIBS})

