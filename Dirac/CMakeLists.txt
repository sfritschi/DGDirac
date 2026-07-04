cmake_minimum_required(VERSION 3.0)
project("Dirac")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# Note: Assumes that MPI & MFEM have been built & installed separately
find_package(MPI REQUIRED)
find_package(mfem REQUIRED NAMES MFEM)

# Convergence study using manufactured solution
add_executable(convergence
    src/dirac.cpp
    src/convergence.cpp
)

# Dirac solver for manufactured solution
add_executable(manufactured
    src/dirac.cpp
    src/manufactured.cpp
)

# Dirac solver for specified boundary data
add_executable(solve
    src/dirac.cpp
    src/solve.cpp
)

# Multiple timed solver runs for given #MPI-processes -> speedup analysis
add_executable(speedup
    src/dirac.cpp
    src/speedup.cpp
)

# Parameter study for boundary face field
add_executable(parameters
    src/dirac.cpp
    src/parameters.cpp
)

include_directories(${MPI_CXX_INCLUDE_PATH})
include_directories(${CMAKE_SOURCE_DIR}/../common)
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${MFEM_INCLUDE_DIRS})

# Set libraries used by all executables
set(LIBS ${MPI_CXX_LIBRARIES} ${MFEM_LIBRARIES})

target_link_libraries(convergence ${LIBS})
target_link_libraries(manufactured ${LIBS})
target_link_libraries(solve ${LIBS})
target_link_libraries(speedup ${LIBS})
target_link_libraries(parameters ${LIBS})

