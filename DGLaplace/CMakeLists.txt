cmake_minimum_required(VERSION 3.0)
project("Laplace")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# Note: Assumes that MPI & MFEM have been built & installed separately
find_package(MPI REQUIRED)
find_package(mfem REQUIRED NAMES MFEM)

# Solve 2D Laplace equation using DG method
add_executable(laplace laplace.cpp)

include_directories(${MPI_CXX_INCLUDE_PATH})
include_directories(${MFEM_INCLUDE_DIRS})

# Set libraries used by all executables
set(LIBS ${MPI_CXX_LIBRARIES} ${MFEM_LIBRARIES})

target_link_libraries(laplace ${LIBS})

