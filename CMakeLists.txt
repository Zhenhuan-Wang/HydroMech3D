cmake_minimum_required(VERSION 3.12)

project(HydroMech3D VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the build type." FORCE)
endif()

option(USE_NETCDF "Enable NetCDF output support" OFF)
option(HYDROMECH_HMATRIX_USE_BLAS
  "Use an available CBLAS implementation for H-matrix matvecs" ON)
option(HYDROMECH_USE_MPI
  "Distribute H-matrix blocks across MPI ranks" OFF)

find_package(Armadillo REQUIRED)
find_package(OpenMP)
if(HYDROMECH_USE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()
include(CTest)

# Public fluid physics and CPU numerics. Hardware-specific applications supply
# a FluidBackendFactory; this library has no dependency on device runtimes.
add_library(HydroMech3DFluid STATIC
  src/Fluid/CpuFluidBackend.cpp
  src/Fluid/FaultFluidModel.cpp
  src/Fluid/FluidStepper.cpp
  src/Fluid/HydraulicDiffusion.cpp
  src/Fluid/ImplicitDiffusion.cpp
)
target_include_directories(HydroMech3DFluid PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${ARMADILLO_INCLUDE_DIRS}
)
target_link_libraries(HydroMech3DFluid PUBLIC ${ARMADILLO_LIBRARIES})
target_compile_features(HydroMech3DFluid PUBLIC cxx_std_17)
if(OpenMP_CXX_FOUND)
  # Preserve the solver's Armadillo/OpenMP execution configuration after moving
  # its numerical sources out of the executable target.
  target_link_libraries(HydroMech3DFluid PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(HydroMech3DHMatrix STATIC
  src/HMatrix/CompressedOperator.cpp
  src/Parallel/MpiContext.cpp
)

target_include_directories(HydroMech3DHMatrix PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(HydroMech3DHMatrix PUBLIC OpenMP::OpenMP_CXX)
endif()

if(HYDROMECH_USE_MPI)
  # PUBLIC: MpiContext.h is included by the executables, and the macro must
  # agree everywhere or the single-rank stubs and the real calls disagree.
  target_compile_definitions(HydroMech3DHMatrix PUBLIC HYDROMECH_USE_MPI=1)
  target_link_libraries(HydroMech3DHMatrix PUBLIC MPI::MPI_CXX)
  message(STATUS "H-matrix block distribution: MPI enabled")
else()
  message(STATUS "H-matrix block distribution: single process")
endif()

if(HYDROMECH_HMATRIX_USE_BLAS)
  find_package(BLAS QUIET)
  set(_hmatrix_blas_prefixes)
  foreach(_blas_library IN LISTS BLAS_LIBRARIES)
    if(IS_ABSOLUTE "${_blas_library}")
      get_filename_component(_blas_library_dir "${_blas_library}" DIRECTORY)
      get_filename_component(_blas_prefix "${_blas_library_dir}" DIRECTORY)
      list(APPEND _hmatrix_blas_prefixes "${_blas_prefix}")
    endif()
  endforeach()
  find_path(HYDROMECH_CBLAS_INCLUDE_DIR
    NAMES cblas.h
    HINTS ${CBLAS_INCLUDE_DIR} ${_hmatrix_blas_prefixes}
    PATH_SUFFIXES include include/openblas)

  if(BLAS_FOUND AND HYDROMECH_CBLAS_INCLUDE_DIR)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES "${HYDROMECH_CBLAS_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES "${BLAS_LIBRARIES}")
    check_cxx_source_compiles(
      "#include <cblas.h>
       int main() {
         double a[1] = {1.0};
         double x[1] = {1.0};
         double y[1] = {0.0};
         cblas_dgemv(CblasRowMajor, CblasNoTrans, 1, 1, 1.0, a, 1,
                     x, 1, 0.0, y, 1);
         return y[0] == 1.0 ? 0 : 1;
       }"
      HYDROMECH_HAVE_CBLAS)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
  endif()

  if(BLAS_FOUND AND HYDROMECH_CBLAS_INCLUDE_DIR AND
     HYDROMECH_HAVE_CBLAS)
    target_compile_definitions(HydroMech3DHMatrix PRIVATE
      HYDROMECH_HMATRIX_USE_CBLAS=1)
    target_include_directories(HydroMech3DHMatrix SYSTEM PRIVATE
      "${HYDROMECH_CBLAS_INCLUDE_DIR}")
    target_link_libraries(HydroMech3DHMatrix PUBLIC ${BLAS_LIBRARIES})
    message(STATUS "H-matrix matvec backend: CBLAS")
  else()
    message(STATUS
      "H-matrix matvec backend: scalar fallback (CBLAS unavailable)")
  endif()
else()
  message(STATUS "H-matrix matvec backend: scalar fallback")
endif()

# The simulator and tensor postprocessor use the same geometry and stress kernels.
set(HYDROMECH_MESH_SOURCES
  src/Mesh/Mesh.cpp
  src/Mesh/RectMeshGeometry.cpp
  src/Mesh/TriMeshGeometry.cpp
  src/Mesh/Utils.cpp
)
set(HYDROMECH_STRESS_KERNEL_SOURCES
  src/ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.cpp
  src/ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.cpp
  src/ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.cpp
  src/ElasticKernelsP0/TriFullSpace/TriangleDislocationFullSpace.cpp
  src/ElasticKernelsP0/TriHalfSpace/TriangleDislocationHalfSpace.cpp
)

add_library(HydroMech3DSolver STATIC
  src/Application/RunApplication.cpp
  src/Application/loadProgramArguments.cpp
  src/Input/CaseInputLoader.cpp
  src/Input/ImportJsonInputData.cpp
  src/EQsolver.cpp
  src/Solution.cpp
  src/RK45.cpp
  src/TimeIntegration/RKStageKinematics.h
  src/Fluid/AnalyticalVolumePorePressure.cpp
  src/Elasticity/AssembleElasticityMatrix.cpp
  src/Elasticity/ElasticOperator.cpp
  src/Elasticity/MeanStressOperator.cpp
  src/ElasticKernelsP0/RectFullSpace/RectangleFullSpaceTractionKernelP0.cpp
  src/ElasticKernelsP0/TriCommon/TriangleElasticKernelP0.cpp
  src/ElasticKernelsP0/TriHalfSpace/TriangleHalfSpaceKernelP0.cpp
  src/HMatrix/HMatrixElasticOperator.cpp
  src/PeriodicFFT/PeriodicShearOperator.cpp
  src/Poroelasticity/OffFaultPoroelasticity.cpp
  src/Poroelasticity/OffFaultBulkPressureHMatrix.cpp
  src/Poroelasticity/OffFaultPressureTractionHMatrix.cpp
  src/Output/ExportBackgroundStress.cpp
  src/Output/JsonFile.cpp
  src/Output/RunOutput.cpp
  ${HYDROMECH_MESH_SOURCES}
  ${HYDROMECH_STRESS_KERNEL_SOURCES}
)

target_compile_definitions(HydroMech3DSolver PRIVATE
  HYDROMECH_VERSION="${PROJECT_VERSION}-dev")

# Old batch jobs can explicitly build their previous command name. The
# default build and installation contain only the canonical executable.
function(hydromech_legacy_target name solver)
  add_custom_target(${name}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:${solver}>" "$<TARGET_FILE_DIR:${solver}>/${name}${CMAKE_EXECUTABLE_SUFFIX}"
    DEPENDS ${solver} VERBATIM)
endfunction()

add_executable(HydroMech3D src/main.cpp)
target_link_libraries(HydroMech3D PRIVATE HydroMech3DSolver)
hydromech_legacy_target(3DEQSim HydroMech3D)

if(BUILD_TESTING)
  add_test(NAME cli_help COMMAND HydroMech3D --help)
  set_tests_properties(cli_help PROPERTIES PASS_REGULAR_EXPRESSION "HydroMech3D.*-i")
  add_test(NAME cli_version COMMAND HydroMech3D --version)
  set_tests_properties(cli_version PROPERTIES PASS_REGULAR_EXPRESSION "HydroMech3D ${PROJECT_VERSION}")
endif()

add_executable(HydroMech3D_offfault
  src/off_fault_tensors.cpp
  src/Output/OffFaultTensorPostprocessor.cpp
  ${HYDROMECH_MESH_SOURCES}
  ${HYDROMECH_STRESS_KERNEL_SOURCES}
)

target_include_directories(HydroMech3DSolver PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/JSON
  ${ARMADILLO_INCLUDE_DIRS}
)

target_compile_definitions(HydroMech3DSolver PRIVATE
  HYDROMECH_HMATRIX_PLOT_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/plot_hmatrix_structure.py"
)

target_include_directories(HydroMech3D_offfault PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/JSON
  ${ARMADILLO_INCLUDE_DIRS}
)

target_link_libraries(HydroMech3DSolver PUBLIC ${ARMADILLO_LIBRARIES})
target_link_libraries(HydroMech3DSolver PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(HydroMech3DSolver PUBLIC HydroMech3DHMatrix)
target_link_libraries(HydroMech3DSolver PUBLIC HydroMech3DFluid)

target_link_libraries(HydroMech3D_offfault PRIVATE ${ARMADILLO_LIBRARIES})
target_link_libraries(HydroMech3D_offfault PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(HydroMech3D_offfault PRIVATE HydroMech3DHMatrix)

if(OpenMP_CXX_FOUND)
  target_link_libraries(HydroMech3DSolver PUBLIC OpenMP::OpenMP_CXX)
  target_link_libraries(HydroMech3D_offfault PRIVATE OpenMP::OpenMP_CXX)
endif()

if(USE_NETCDF)
  find_path(NETCDF_CXX_INCLUDE_DIR netcdf
    HINTS ENV NETCDF_DIR ENV NETCDFCXX_DIR
    PATH_SUFFIXES include)
  find_library(NETCDF_CXX_STATIC_LIBRARY NAMES libnetcdf-cxx4.a netcdf-cxx4.a
    HINTS ENV NETCDFCXX_DIR ENV NETCDF_DIR
    PATH_SUFFIXES lib)
  find_library(NETCDF_CXX_SHARED_LIBRARY NAMES netcdf-cxx4 netcdf_c++4
    HINTS ENV NETCDFCXX_DIR ENV NETCDF_DIR
    PATH_SUFFIXES lib)
  find_library(NETCDF_LIBRARY NAMES netcdf
    HINTS ENV NETCDF_DIR
    PATH_SUFFIXES lib)

  if(NOT NETCDF_CXX_INCLUDE_DIR OR (NOT NETCDF_CXX_STATIC_LIBRARY AND NOT NETCDF_CXX_SHARED_LIBRARY) OR NOT NETCDF_LIBRARY)
    message(FATAL_ERROR "NetCDF C++ headers/libs not found. Set NETCDF_DIR/NETCDFCXX_DIR or disable USE_NETCDF.")
  endif()

  if(NETCDF_CXX_STATIC_LIBRARY)
    set(NETCDF_CXX_LINK_LIBRARY "${NETCDF_CXX_STATIC_LIBRARY}")
    message(STATUS "Using static NetCDF C++ library: ${NETCDF_CXX_LINK_LIBRARY}")
  else()
    set(NETCDF_CXX_LINK_LIBRARY "${NETCDF_CXX_SHARED_LIBRARY}")
    message(STATUS "Using shared NetCDF C++ library: ${NETCDF_CXX_LINK_LIBRARY}")
  endif()

  target_compile_definitions(HydroMech3DSolver PUBLIC USE_NETCDF)
  target_include_directories(HydroMech3DSolver PUBLIC ${NETCDF_CXX_INCLUDE_DIR})
  target_link_libraries(HydroMech3DSolver PUBLIC ${NETCDF_CXX_LINK_LIBRARY} ${NETCDF_LIBRARY})
  target_compile_definitions(HydroMech3D_offfault PRIVATE USE_NETCDF)
  target_include_directories(HydroMech3D_offfault PRIVATE ${NETCDF_CXX_INCLUDE_DIR})
  target_link_libraries(HydroMech3D_offfault PRIVATE ${NETCDF_CXX_LINK_LIBRARY} ${NETCDF_LIBRARY})
endif()

install(TARGETS HydroMech3D HydroMech3D_offfault RUNTIME DESTINATION bin)
