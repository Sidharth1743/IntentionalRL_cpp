cmake_minimum_required(VERSION 3.21)

project(intentionalrl LANGUAGES CXX)

# Build settings (latest C++ standard supported by the toolchain; g++ >= 13 required)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# pybind11 + Python (Development.Module ensures proper extension build flags)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Keep the source order so declarations in each implementation precede users
# (the component declarations live in their .cpp files; the agent header and
# pybind.cpp come after the components they use).
pybind11_add_module(intentionalrl_core
        src/cpp/Tensor.cpp
        src/cpp/Optimizer.cpp
        src/cpp/NormalizationWrappers.cpp
        src/cpp/SparseInit.cpp
        src/cpp/Layers.cpp
        src/cpp/IntentionalAC.cpp
        src/cpp/IntentionalQ.cpp
        src/cpp/pybind.cpp
)
set_target_properties(intentionalrl_core PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE BATCH UNITY_BUILD_BATCH_SIZE 0)
target_compile_options(intentionalrl_core PRIVATE -O3 -ffp-contract=off)
# SIMD kernels (plane FMA/dot) need AVX2+FMA codegen; guarded by the
# INTENTIONALRL_AVX2 macro in Layers.cpp with scalar fallbacks elsewhere.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64|x86_64)" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(intentionalrl_core PRIVATE -mavx2 -mfma)
endif()
option(INTENTIONALRL_NATIVE "Tune the core for the local CPU" OFF)
if(INTENTIONALRL_NATIVE)
    target_compile_options(intentionalrl_core PRIVATE -march=native)
endif()

# Let scikit-build-core place the extension correctly inside the wheel
# (use SKBUILD_PLATLIB_DIR instead of Python_SITEARCH)
install(TARGETS intentionalrl_core
        LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}"
        ARCHIVE DESTINATION "${SKBUILD_PLATLIB_DIR}"
        RUNTIME DESTINATION "${SKBUILD_PLATLIB_DIR}"
)
