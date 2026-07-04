cmake_minimum_required(VERSION 3.0)
project("Testing")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Debug")

# Note: Assumes that MPI & MFEM have been built & installed separately
find_package(MPI REQUIRED)
find_package(mfem REQUIRED NAMES MFEM)

# Fetch googletest from archived commit
include(FetchContent)
FetchContent_Declare(
  googletest
  # Specify the commit and update it regularly
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Unit tests for custom linear/bilinear form integrators and coefficients
add_executable(testing testing.cpp)

include_directories(${MPI_CXX_INCLUDE_PATH})
include_directories(${CMAKE_SOURCE_DIR}/../common)
include_directories(${MFEM_INCLUDE_DIRS})

# Set libraries used by all executables
set(LIBS ${MPI_CXX_LIBRARIES} ${MFEM_LIBRARIES} gtest_main)

target_link_libraries(testing ${LIBS})

