# SPDX-License-Identifier: BSD-3-Clause
# Internal-only CPU-specific optimisation flag. Never attached to bsi::bspline_image
# and never exported: binaries built with it only run on compatible CPUs.

include(CheckCXXCompilerFlag)

add_library(bsi_native INTERFACE)

if(BSI_NATIVE)
  if(MSVC)
    message(STATUS "BSI_NATIVE ignored with MSVC")
  else()
    check_cxx_compiler_flag(-march=native BSI_HAS_MARCH_NATIVE)
    if(BSI_HAS_MARCH_NATIVE)
      set(_bsi_native_flag -march=native)
    else()
      check_cxx_compiler_flag(-mcpu=native BSI_HAS_MCPU_NATIVE)
      if(BSI_HAS_MCPU_NATIVE)
        set(_bsi_native_flag -mcpu=native)
      endif()
    endif()

    if(_bsi_native_flag)
      target_compile_options(bsi_native INTERFACE ${_bsi_native_flag})
      # The flag reads the same on every machine: without this definition, configuring a build
      # directory again on another CPU would keep the objects compiled for the first one.
      file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bsi_empty.cpp" "")
      # CXX="launcher compiler" is split by CMake into the compiler and this first argument.
      separate_arguments(_bsi_cxx_arg1 NATIVE_COMMAND "${CMAKE_CXX_COMPILER_ARG1}")
      execute_process(
        COMMAND ${CMAKE_CXX_COMPILER} ${_bsi_cxx_arg1} ${_bsi_native_flag} -dM -E
                "${CMAKE_CURRENT_BINARY_DIR}/bsi_empty.cpp"
        RESULT_VARIABLE _bsi_native_result
        OUTPUT_VARIABLE _bsi_native_macros
        ERROR_QUIET)
      if(_bsi_native_result EQUAL 0)
        string(SHA1 _bsi_native_id "${_bsi_native_macros}")
        target_compile_definitions(bsi_native INTERFACE BSI_NATIVE_ID=${_bsi_native_id})
      else()
        message(WARNING
          "BSI_NATIVE: CPU not identified; delete the build directory before reusing it on another machine")
      endif()
      message(STATUS
        "BSI_NATIVE: ${_bsi_native_flag} (binaries only run on CPUs compatible with this machine)")
    else()
      message(WARNING "BSI_NATIVE requested but neither -march=native nor -mcpu=native is supported")
    endif()
  endif()
endif()
