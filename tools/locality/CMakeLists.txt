cmake_minimum_required(VERSION 3.16)
project(mldsa_locality_check C ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(LOCALITY_USE_NATIVE_BACKEND
    "Enable native x86-64 AVX2/BMI2 mldsa-native backend when supported by host and compiler"
    ON)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(MLDSA_NATIVE_DIR "${REPO_ROOT}/third_party/mldsa-native/mldsa")

if(NOT EXISTS "${MLDSA_NATIVE_DIR}/mldsa_native.c")
    message(FATAL_ERROR "Vendored mldsa-native not found at ${MLDSA_NATIVE_DIR}")
endif()

include(CheckCSourceRuns)
set(MLDSA_NATIVE_ENABLED OFF)
set(MLDSA_NATIVE_FLAGS "")

if(LOCALITY_USE_NATIVE_BACKEND AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mbmi2")
    check_c_source_runs("
        int main(void) {
            __asm__ volatile(\"vpxor %%ymm0, %%ymm1, %%ymm2\" ::: \"ymm0\", \"ymm1\", \"ymm2\");
            __asm__ volatile(\"pdep %%eax, %%ebx, %%ecx\" ::: \"eax\", \"ebx\", \"ecx\");
            return 0;
        }
    " HOST_SUPPORTS_AVX2_BMI2)
    set(CMAKE_REQUIRED_FLAGS "")
    if(HOST_SUPPORTS_AVX2_BMI2)
        set(MLDSA_NATIVE_ENABLED ON)
        list(APPEND MLDSA_NATIVE_FLAGS -mavx2 -mbmi2)
        message(STATUS "mldsa-native backend: x86-64 AVX2/BMI2 native")
    else()
        message(STATUS "mldsa-native backend: portable C (AVX2/BMI2 unavailable)")
    endif()
else()
    message(STATUS "mldsa-native backend: portable C")
endif()

function(add_locality_target PARAM_SET)
    set(LIB_TARGET "mldsa_native_${PARAM_SET}")
    set(EXE_TARGET "locality_check_${PARAM_SET}")

    if(NOT TARGET ${LIB_TARGET})
        set(LIB_SOURCES "${MLDSA_NATIVE_DIR}/mldsa_native.c")
        if(MLDSA_NATIVE_ENABLED)
            list(APPEND LIB_SOURCES "${MLDSA_NATIVE_DIR}/mldsa_native_asm.S")
        endif()

        add_library(${LIB_TARGET} STATIC ${LIB_SOURCES})
        target_include_directories(${LIB_TARGET} PUBLIC
            "${MLDSA_NATIVE_DIR}"
            "${MLDSA_NATIVE_DIR}/src")
        target_compile_definitions(${LIB_TARGET} PUBLIC
            MLD_CONFIG_PARAMETER_SET=${PARAM_SET}
            MLD_CONFIG_NO_RANDOMIZED_API)
        if(MLDSA_NATIVE_ENABLED)
            target_compile_definitions(${LIB_TARGET} PUBLIC
                MLD_CONFIG_USE_NATIVE_BACKEND_ARITH
                MLD_CONFIG_USE_NATIVE_BACKEND_FIPS202
                MLD_FORCE_X86_64)
            target_compile_options(${LIB_TARGET} PUBLIC ${MLDSA_NATIVE_FLAGS})
        endif()
        target_compile_options(${LIB_TARGET} PRIVATE -O3)
    endif()

    add_executable(${EXE_TARGET} locality_check.c)
    target_link_libraries(${EXE_TARGET} PRIVATE ${LIB_TARGET})
    target_compile_options(${EXE_TARGET} PRIVATE
        -O3
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion)
endfunction()

add_locality_target(44)
add_locality_target(65)
add_locality_target(87)
