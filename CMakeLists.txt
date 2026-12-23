cmake_minimum_required(VERSION 3.16)
project(sieve C ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(SIEVE_BUILD_TESTS "Build Sieve unit and differential tests" ON)
option(SIEVE_BUILD_BENCH "Build Sieve kernel benchmarks" ON)
option(SIEVE_BUILD_APPS "Build Sieve dealer and networked party binaries" ON)
set(SIEVE_ENABLE_TLS "AUTO" CACHE STRING
    "Enable TLS 1.3 support via OpenSSL (AUTO, ON, OFF)")
set_property(CACHE SIEVE_ENABLE_TLS PROPERTY STRINGS AUTO ON OFF)
option(SIEVE_BUILD_LOCALITY "Build tools/locality validator targets" ON)
option(SIEVE_ENABLE_PROFILE
    "Enable fine-grained cycle-counter phase profiling" OFF)
option(SIEVE_BENCH_SWITCHES "Enable benchmark and test CLI switches" OFF)

option(SIEVE_CT_TEST
    "Build constant-time Valgrind Memcheck test target" OFF)
# OFF builds no AVX-512 translation unit, so together with
# -march=x86-64-v3 the binaries contain no EVEX instruction at all.
option(SIEVE_ENABLE_AVX512 "Build the hand-written AVX-512 kernels" ON)
set(SIEVE_FORCE_BACKEND "" CACHE STRING
    "Optional compile-time backend override (SIEVE_BACKEND_REF, etc.)")
set(SIEVE_SANITIZE "" CACHE STRING
    "Optional compiler sanitizer list (e.g. address,undefined)")

if(NOT SIEVE_SANITIZE STREQUAL "")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C>:-fsanitize=${SIEVE_SANITIZE}>
        $<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>
        $<$<COMPILE_LANGUAGE:C>:-fno-sanitize-recover=all>
        $<$<COMPILE_LANGUAGE:C>:-g>)
    add_link_options(-fsanitize=${SIEVE_SANITIZE})
    message(STATUS "Sieve sanitizers enabled: ${SIEVE_SANITIZE}")
endif()

if(SIEVE_ENABLE_PROFILE)
    add_compile_definitions(SIEVE_PROFILE=1)
endif()

include(CheckCCompilerFlag)
find_package(Threads REQUIRED)

# Reproducible binaries: map the source and build directories out of the
# paths the compiler embeds (__FILE__ in assertions and messages, debug
# information), so builds of one tree in different directories agree.
check_c_compiler_flag("-ffile-prefix-map=/a=b" SIEVE_HAVE_FILE_PREFIX_MAP)
if(SIEVE_HAVE_FILE_PREFIX_MAP)
    add_compile_options(
        "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
        "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build")
endif()

# GCC 15 miscompiles some loops when it auto-vectorizes with 512-bit vectors
# (-march=x86-64-v4, znver4/5 and similar AVX-512 targets): a 16-lane int64
# multiply-accumulate in src/prep/prep.c produced wrong results. That loop
# carries a pragma; as a safety net for other loops, builds with GCC 15 on
# x86-64 also limit auto-vectorization to 256-bit vectors. Hand-written
# AVX-512 kernels use intrinsics and keep their 512-bit vectors.
option(SIEVE_GCC15_AUTOVEC_256
    "With GCC 15 on x86-64, limit auto-vectorization to 256-bit vectors" ON)
if(SIEVE_GCC15_AUTOVEC_256 AND
   CMAKE_C_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 15 AND
   CMAKE_C_COMPILER_VERSION VERSION_LESS 16 AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-mprefer-vector-width=256>)
    message(STATUS "GCC 15: auto-vectorization limited to 256-bit vectors")
endif()

set(SIEVE_WARN_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion)

set(SIEVE_CORE_SOURCES
    src/sieve_simd.c
    src/fq/fq_ref.c
    src/fq/fq_dispatch.c
    src/shamir/shamir_ref.c
    src/shamir/shamir_dispatch.c
    src/gate/gate_ref.c
    src/gate/gate_dispatch.c
    src/sparse/sparse_ref.c
    src/sparse/sparse_dispatch.c
    src/pack/pack_ref.c
    src/pack/pack_dispatch.c
    src/protocol/sim_net.c
    src/mpc/fq4.c
    src/mpc/mpc_ctx.c
    src/mpc/mpc_share.c
    src/mpc/mpc_mul.c)

set(SIEVE_SIMD_SOURCES "")
set(SIEVE_SIMD_DEFS "")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    check_c_compiler_flag("-mavx2" SIEVE_CC_HAS_AVX2)
    if(SIEVE_CC_HAS_AVX2)
        set(SIEVE_AVX2_SOURCES
            src/fq/fq_avx2.c
            src/shamir/shamir_avx2.c
            src/gate/gate_avx2.c
            src/sparse/sparse_avx2.c
            src/pack/pack_avx2.c)
        set_source_files_properties(${SIEVE_AVX2_SOURCES} PROPERTIES
            COMPILE_OPTIONS "-mavx2")
        list(APPEND SIEVE_SIMD_SOURCES ${SIEVE_AVX2_SOURCES})
        list(APPEND SIEVE_SIMD_DEFS SIEVE_HAVE_AVX2=1)
    endif()

    set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512dq -mavx512bw -mavx512vl")
    check_c_compiler_flag("-mavx512vl" SIEVE_CC_HAS_AVX512)
    set(CMAKE_REQUIRED_FLAGS "")
    if(SIEVE_CC_HAS_AVX512 AND SIEVE_ENABLE_AVX512)
        set(SIEVE_AVX512_SOURCES
            src/fq/fq_avx512.c
            src/shamir/shamir_avx512.c
            src/gate/gate_avx512.c
            src/sparse/sparse_avx512.c
            src/pack/pack_avx512.c)
        set_source_files_properties(${SIEVE_AVX512_SOURCES} PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl")
        list(APPEND SIEVE_SIMD_SOURCES ${SIEVE_AVX512_SOURCES})
        list(APPEND SIEVE_SIMD_DEFS SIEVE_HAVE_AVX512=1)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(SIEVE_NEON_SOURCES
        src/fq/fq_neon.c
        src/shamir/shamir_neon.c
        src/gate/gate_neon.c
        src/sparse/sparse_neon.c
        src/pack/pack_neon.c)
    list(APPEND SIEVE_SIMD_SOURCES ${SIEVE_NEON_SOURCES})
    list(APPEND SIEVE_SIMD_DEFS SIEVE_HAVE_NEON=1)
endif()

add_library(sieve STATIC ${SIEVE_CORE_SOURCES} ${SIEVE_SIMD_SOURCES})
target_include_directories(sieve PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(sieve PRIVATE -O3 ${SIEVE_WARN_FLAGS})
target_compile_definitions(sieve PRIVATE ${SIEVE_SIMD_DEFS})
target_link_libraries(sieve PUBLIC Threads::Threads)
if(NOT SIEVE_FORCE_BACKEND STREQUAL "")
    target_compile_definitions(sieve PUBLIC
        SIEVE_FORCE_BACKEND=${SIEVE_FORCE_BACKEND})
endif()

add_library(sieve_net STATIC
    src/net/net.c
    src/net/notice.c
    src/mpc/mpc_net.c)
target_include_directories(sieve_net PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(sieve_net PRIVATE -O3 ${SIEVE_WARN_FLAGS})
target_link_libraries(sieve_net PUBLIC m)
set(SIEVE_TLS_MIN_OPENSSL_VERSION "3.5.0")
set(SIEVE_TLS_ACTIVE OFF)
if(SIEVE_ENABLE_TLS STREQUAL "AUTO")
    find_package(OpenSSL ${SIEVE_TLS_MIN_OPENSSL_VERSION} QUIET)
    if(OpenSSL_FOUND)
        set(SIEVE_TLS_ACTIVE ON)
        message(STATUS
            "Sieve TLS 1.3 enabled (OpenSSL ${OPENSSL_VERSION}; "
            "X25519MLKEM768 + ML-DSA-65)")
    else()
        if(OPENSSL_VERSION)
            message(STATUS
                "Sieve TLS 1.3 disabled: found OpenSSL ${OPENSSL_VERSION}, "
                "but post-quantum TLS 1.3 requires OpenSSL >= "
                "${SIEVE_TLS_MIN_OPENSSL_VERSION}. Build OpenSSL 3.5 with "
                "scripts/build_openssl.sh and pass "
                "-DOPENSSL_ROOT_DIR=<prefix>.")
        else()
            message(STATUS
                "Sieve TLS 1.3 disabled: OpenSSL >= "
                "${SIEVE_TLS_MIN_OPENSSL_VERSION} not found. Build OpenSSL "
                "3.5 with scripts/build_openssl.sh and pass "
                "-DOPENSSL_ROOT_DIR=<prefix>.")
        endif()
    endif()
elseif(SIEVE_ENABLE_TLS)
    find_package(OpenSSL ${SIEVE_TLS_MIN_OPENSSL_VERSION} QUIET)
    if(NOT OpenSSL_FOUND)
        if(OPENSSL_VERSION)
            message(FATAL_ERROR
                "SIEVE_ENABLE_TLS=ON requires OpenSSL >= "
                "${SIEVE_TLS_MIN_OPENSSL_VERSION} for post-quantum TLS 1.3 "
                "(X25519MLKEM768 + ML-DSA-65), but found OpenSSL "
                "${OPENSSL_VERSION}. Build OpenSSL 3.5 with "
                "scripts/build_openssl.sh and pass "
                "-DOPENSSL_ROOT_DIR=<prefix>.")
        else()
            message(FATAL_ERROR
                "SIEVE_ENABLE_TLS=ON requires OpenSSL >= "
                "${SIEVE_TLS_MIN_OPENSSL_VERSION} for post-quantum TLS 1.3 "
                "(X25519MLKEM768 + ML-DSA-65), but OpenSSL was not found. "
                "Build OpenSSL 3.5 with scripts/build_openssl.sh and pass "
                "-DOPENSSL_ROOT_DIR=<prefix>.")
        endif()
    endif()
    set(SIEVE_TLS_ACTIVE ON)
    message(STATUS
        "Sieve TLS 1.3 enabled (OpenSSL ${OPENSSL_VERSION}; "
        "X25519MLKEM768 + ML-DSA-65)")
endif()
if(SIEVE_TLS_ACTIVE)
    target_compile_definitions(sieve_net PUBLIC SIEVE_ENABLE_TLS=1)
    target_link_libraries(sieve_net PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    set(_sieve_ssl_lib "${OPENSSL_SSL_LIBRARY}")
    if(NOT _sieve_ssl_lib AND TARGET OpenSSL::SSL)
        get_target_property(_sieve_ssl_lib OpenSSL::SSL IMPORTED_LOCATION)
    endif()
    if(_sieve_ssl_lib)
        get_filename_component(SIEVE_OPENSSL_LIBDIR "${_sieve_ssl_lib}" DIRECTORY)
        if(SIEVE_OPENSSL_LIBDIR)
            target_link_options(sieve_net PUBLIC
                "LINKER:-rpath,${SIEVE_OPENSSL_LIBDIR}")
            get_filename_component(_sieve_openssl_prefix
                "${SIEVE_OPENSSL_LIBDIR}" DIRECTORY)
        endif()
    endif()
    find_program(SIEVE_OPENSSL_EXECUTABLE
        NAMES openssl
        HINTS "${OPENSSL_ROOT_DIR}/bin" "${_sieve_openssl_prefix}/bin"
        NO_DEFAULT_PATH)
    if(NOT SIEVE_OPENSSL_EXECUTABLE)
        find_program(SIEVE_OPENSSL_EXECUTABLE NAMES openssl)
    endif()
endif()

if(SIEVE_BUILD_TESTS)
    enable_testing()
    set(SIEVE_TEST_NAMES
        test_fq
        test_shamir
        test_gate
        test_sparse
        test_pack)
    foreach(TEST_NAME IN LISTS SIEVE_TEST_NAMES)
        add_executable(${TEST_NAME} "tests/${TEST_NAME}.c")
        target_link_libraries(${TEST_NAME} PRIVATE sieve)
        target_compile_options(${TEST_NAME} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endforeach()

    add_executable(test_notice tests/test_notice.c)
    target_link_libraries(test_notice PRIVATE sieve_net)
    target_compile_options(test_notice PRIVATE -O3 ${SIEVE_WARN_FLAGS})
    add_test(NAME test_notice COMMAND test_notice)

    add_executable(test_net tests/test_net.c)
    target_link_libraries(test_net PRIVATE sieve sieve_net)
    target_compile_options(test_net PRIVATE -O3 ${SIEVE_WARN_FLAGS})
    add_test(NAME test_net COMMAND test_net)
    # Real-socket timing checks: keep other tests from competing for cores.
    set_tests_properties(test_net PROPERTIES RUN_SERIAL TRUE)

    add_executable(test_mpc tests/test_mpc.c)
    target_link_libraries(test_mpc PRIVATE sieve sieve_net)
    target_compile_options(test_mpc PRIVATE -O3 ${SIEVE_WARN_FLAGS})
    add_test(NAME test_mpc COMMAND test_mpc)
endif()

if(SIEVE_BUILD_BENCH)
    add_executable(bench_kernels bench/bench_kernels.c)
    target_link_libraries(bench_kernels PRIVATE sieve m)
    target_compile_options(bench_kernels PRIVATE -O3 ${SIEVE_WARN_FLAGS})

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64|ARM64)$")
        add_executable(bench_uarch bench/bench_uarch.c)
        target_compile_options(bench_uarch PRIVATE -O3)
    endif()

    add_executable(bench_mpc bench/bench_mpc.c)
    target_link_libraries(bench_mpc PRIVATE sieve)
    target_compile_options(bench_mpc PRIVATE -O3 ${SIEVE_WARN_FLAGS})

    if(SIEVE_TLS_ACTIVE)
        add_executable(bench_tls_handshake bench/bench_tls_handshake.c)
        target_link_libraries(bench_tls_handshake PRIVATE sieve_net)
        target_compile_options(bench_tls_handshake PRIVATE -O3 ${SIEVE_WARN_FLAGS})
    endif()
endif()

# Parameter-set-specific protocol libraries, tests, and benchmarks (44/65/87)
option(SIEVE_USE_MLDSA_NATIVE_BACKEND
    "Enable the native mldsa-native backend (x86-64 AVX2/BMI2 or AArch64 NEON) when supported" ON)

set(SIEVE_MLDSA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mldsa-native/mldsa")
include(CheckCSourceRuns)
set(SIEVE_MLDSA_NATIVE_ON OFF)
set(SIEVE_MLDSA_NATIVE_FLAGS "")

if(SIEVE_USE_MLDSA_NATIVE_BACKEND AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mbmi2")
    check_c_source_runs("
        int main(void) {
            __asm__ volatile(\"vpxor %%ymm0, %%ymm1, %%ymm2\" ::: \"ymm0\", \"ymm1\", \"ymm2\");
            __asm__ volatile(\"pdep %%eax, %%ebx, %%ecx\" ::: \"eax\", \"ebx\", \"ecx\");
            return 0;
        }
    " SIEVE_HOST_AVX2_BMI2)
    set(CMAKE_REQUIRED_FLAGS "")
    if(SIEVE_HOST_AVX2_BMI2)
        set(SIEVE_MLDSA_NATIVE_ON ON)
        list(APPEND SIEVE_MLDSA_NATIVE_FLAGS -mavx2 -mbmi2)
    endif()
elseif(SIEVE_USE_MLDSA_NATIVE_BACKEND AND
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(SIEVE_MLDSA_NATIVE_ON ON)
endif()

function(add_sieve_param_targets PARAM_SET)
    set(MLD_LIB "mldsa_native_${PARAM_SET}")
    set(PROTO_LIB "sieve_${PARAM_SET}")

    if(NOT TARGET ${MLD_LIB})
        set(MLD_SOURCES "${SIEVE_MLDSA_DIR}/mldsa_native.c")
        if(SIEVE_MLDSA_NATIVE_ON)
            list(APPEND MLD_SOURCES "${SIEVE_MLDSA_DIR}/mldsa_native_asm.S")
        endif()
        add_library(${MLD_LIB} STATIC ${MLD_SOURCES})
        target_include_directories(${MLD_LIB} PUBLIC
            "${SIEVE_MLDSA_DIR}"
            "${SIEVE_MLDSA_DIR}/src")
        target_compile_definitions(${MLD_LIB} PUBLIC
            MLD_CONFIG_PARAMETER_SET=${PARAM_SET}
            MLD_CONFIG_NO_RANDOMIZED_API)
        if(SIEVE_MLDSA_NATIVE_ON)
            target_compile_definitions(${MLD_LIB} PUBLIC
                MLD_CONFIG_USE_NATIVE_BACKEND_ARITH
                MLD_CONFIG_USE_NATIVE_BACKEND_FIPS202)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
                target_compile_definitions(${MLD_LIB} PUBLIC MLD_FORCE_X86_64)
            else()
                target_compile_definitions(${MLD_LIB} PUBLIC MLD_FORCE_AARCH64)
            endif()
            target_compile_options(${MLD_LIB} PUBLIC ${SIEVE_MLDSA_NATIVE_FLAGS})
        endif()
        target_compile_options(${MLD_LIB} PRIVATE -O3)
    endif()

    add_library(${PROTO_LIB} STATIC
        src/protocol/dealer.c
        src/protocol/journal.c
        src/protocol/online.c
        src/protocol/sched.c
        src/protocol/wave.c
        src/prep/prep.c
        src/prep/keygen.c
        baselines/quorus2/q2_online.c
        baselines/quorus2/q2lut_online.c)
    target_include_directories(${PROTO_LIB} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${PROTO_LIB} PUBLIC sieve ${MLD_LIB} m)
    target_compile_options(${PROTO_LIB} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

    if(SIEVE_BUILD_TESTS)
        set(ONLINE_TEST "test_online_${PARAM_SET}")
        add_executable(${ONLINE_TEST} tests/test_online.c)
        target_link_libraries(${ONLINE_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${ONLINE_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${ONLINE_TEST} COMMAND ${ONLINE_TEST})

        set(Q2_TEST "test_quorus2_${PARAM_SET}")
        add_executable(${Q2_TEST} tests/test_quorus2.c)
        target_link_libraries(${Q2_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${Q2_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${Q2_TEST} COMMAND ${Q2_TEST})

        set(Q2LUT_TEST "test_quorus2lut_${PARAM_SET}")
        add_executable(${Q2LUT_TEST} tests/test_quorus2lut.c)
        target_link_libraries(${Q2LUT_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${Q2LUT_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${Q2LUT_TEST} COMMAND ${Q2LUT_TEST})

        set(ROBUST_TEST "test_robust_${PARAM_SET}")
        add_executable(${ROBUST_TEST} tests/test_robust.c)
        target_link_libraries(${ROBUST_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${ROBUST_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${ROBUST_TEST} COMMAND ${ROBUST_TEST})

        set(PREP_TEST "test_prep_${PARAM_SET}")
        add_executable(${PREP_TEST} tests/test_prep.c)
        target_link_libraries(${PREP_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${PREP_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${PREP_TEST} COMMAND ${PREP_TEST})

        set(SCHED_TEST "test_sched_${PARAM_SET}")
        add_executable(${SCHED_TEST} tests/test_sched.c)
        target_link_libraries(${SCHED_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${SCHED_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${SCHED_TEST} COMMAND ${SCHED_TEST})

        set(KEYGEN_TEST "test_keygen_${PARAM_SET}")
        add_executable(${KEYGEN_TEST} tests/test_keygen.c)
        target_link_libraries(${KEYGEN_TEST} PRIVATE ${PROTO_LIB} sieve_net)
        target_compile_options(${KEYGEN_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${KEYGEN_TEST} COMMAND ${KEYGEN_TEST})

        set(JOURNAL_TEST "test_journal_${PARAM_SET}")
        add_executable(${JOURNAL_TEST} tests/test_journal.c)
        target_link_libraries(${JOURNAL_TEST} PRIVATE ${PROTO_LIB} sieve_net)
        target_compile_options(${JOURNAL_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${JOURNAL_TEST} COMMAND ${JOURNAL_TEST})
        set_tests_properties(${JOURNAL_TEST} PROPERTIES RUN_SERIAL TRUE)
        if(NOT SIEVE_BENCH_SWITCHES)
            set_tests_properties(${JOURNAL_TEST} PROPERTIES DISABLED TRUE)
        endif()

        set(FAULT_NET_TEST "test_fault_net_${PARAM_SET}")
        add_executable(${FAULT_NET_TEST} tests/test_fault_net.c)
        target_link_libraries(${FAULT_NET_TEST} PRIVATE ${PROTO_LIB} sieve_net)
        target_compile_options(${FAULT_NET_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(NAME ${FAULT_NET_TEST} COMMAND ${FAULT_NET_TEST})
        set_tests_properties(${FAULT_NET_TEST} PROPERTIES RUN_SERIAL TRUE)

        set(KAT_TEST "test_kat_${PARAM_SET}")
        add_executable(${KAT_TEST} tests/test_kat.c)
        target_link_libraries(${KAT_TEST} PRIVATE ${PROTO_LIB})
        target_compile_options(${KAT_TEST} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        add_test(
            NAME ${KAT_TEST}
            COMMAND ${KAT_TEST}
                    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mldsa-native/META.yml")
    endif()

    if(SIEVE_BUILD_BENCH)
        set(ONLINE_BENCH "bench_online_${PARAM_SET}")
        add_executable(${ONLINE_BENCH} bench/bench_online.c)
        target_link_libraries(${ONLINE_BENCH} PRIVATE ${PROTO_LIB})
        target_compile_options(${ONLINE_BENCH} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

        set(PREP_BENCH "bench_prep_${PARAM_SET}")
        add_executable(${PREP_BENCH} bench/bench_prep.c)
        target_link_libraries(${PREP_BENCH} PRIVATE ${PROTO_LIB})
        target_compile_options(${PREP_BENCH} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

        set(SIGN_BENCH "bench_sign_${PARAM_SET}")
        add_executable(${SIGN_BENCH} bench/bench_sign.c)
        target_link_libraries(${SIGN_BENCH} PRIVATE ${MLD_LIB})
        target_compile_options(${SIGN_BENCH} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

        set(SCHED_BENCH "bench_sched_${PARAM_SET}")
        add_executable(${SCHED_BENCH} bench/bench_sched.c)
        target_link_libraries(${SCHED_BENCH} PRIVATE ${PROTO_LIB})
        target_compile_options(${SCHED_BENCH} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

        set(KEYGEN_BENCH "bench_keygen_${PARAM_SET}")
        add_executable(${KEYGEN_BENCH} bench/bench_keygen.c)
        target_link_libraries(${KEYGEN_BENCH} PRIVATE ${PROTO_LIB})
        target_compile_options(${KEYGEN_BENCH} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
    endif()

    if(SIEVE_BUILD_APPS)
        set(DEALER_APP "sieve_dealer_${PARAM_SET}")
        add_executable(${DEALER_APP} apps/sieve_dealer.c)
        target_link_libraries(${DEALER_APP} PRIVATE ${PROTO_LIB} sieve_net)
        target_compile_options(${DEALER_APP} PRIVATE -O3 ${SIEVE_WARN_FLAGS})

        set(PARTY_APP "sieve_party_${PARAM_SET}")
        add_executable(${PARTY_APP} apps/sieve_party.c)
        target_link_libraries(${PARTY_APP} PRIVATE ${PROTO_LIB} sieve_net)
        target_compile_options(${PARTY_APP} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        if(SIEVE_BENCH_SWITCHES)
            target_compile_definitions(${PARTY_APP} PRIVATE SIEVE_BENCH_SWITCHES=1)
            target_compile_definitions(${DEALER_APP} PRIVATE SIEVE_BENCH_SWITCHES=1)
        endif()
    endif()
endfunction()

add_sieve_param_targets(44)
add_sieve_param_targets(65)
add_sieve_param_targets(87)

if(SIEVE_BUILD_TESTS AND SIEVE_BUILD_APPS AND NOT CMAKE_CROSSCOMPILING)
    add_test(
        NAME test_run_local
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_run_local.sh"
                "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(test_run_local PROPERTIES RUN_SERIAL TRUE)

    add_test(
        NAME test_sustained
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sustained.sh"
                "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(test_sustained PROPERTIES RUN_SERIAL TRUE)

    add_test(
        NAME test_interop_verify
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_interop_verify.sh"
                "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(test_interop_verify PROPERTIES RUN_SERIAL TRUE)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        # Abort notices end to end: plaintext, certificate-verified TLS, and
        # the 1000-request cascade under CPU load (label "load"; it runs
        # only with SIEVE_RUN_LOAD_TESTS=1 and is skipped otherwise).
        add_test(
            NAME test_notice_e2e
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_notice_e2e.py"
                    "${CMAKE_CURRENT_BINARY_DIR}" plain)
        add_test(
            NAME test_notice_e2e_tls
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_notice_e2e.py"
                    "${CMAKE_CURRENT_BINARY_DIR}" tls)
        add_test(
            NAME test_a3_wave_start
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_notice_e2e.py"
                    "${CMAKE_CURRENT_BINARY_DIR}" a3-wave-start)
        add_test(
            NAME test_bench_switches
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bench_switches.py"
                    "$<TARGET_FILE:sieve_party_44>"
                    "$<TARGET_FILE:sieve_dealer_44>" "${SIEVE_BENCH_SWITCHES}")
        add_test(
            NAME test_transport_cli
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_transport_cli.py"
                    "$<TARGET_FILE:sieve_party_44>")
        add_test(
            NAME test_admission_cutoff
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_notice_e2e.py"
                    "${CMAKE_CURRENT_BINARY_DIR}" admission-cutoff)
        add_test(
            NAME test_notice_load
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_notice_e2e.py"
                    "${CMAKE_CURRENT_BINARY_DIR}" load)
        set_tests_properties(test_notice_e2e test_notice_e2e_tls
            test_a3_wave_start
            PROPERTIES RUN_SERIAL TRUE LABELS "notice")
        if(SIEVE_TLS_ACTIVE AND SIEVE_OPENSSL_EXECUTABLE)
            set_tests_properties(test_notice_e2e_tls PROPERTIES
                ENVIRONMENT "OPENSSL=${SIEVE_OPENSSL_EXECUTABLE}")
        endif()
        if(NOT SIEVE_TLS_ACTIVE)
            set_tests_properties(test_notice_e2e_tls PROPERTIES
                DISABLED TRUE)
        endif()
        set_tests_properties(test_notice_load PROPERTIES
            RUN_SERIAL TRUE LABELS "load" SKIP_RETURN_CODE 77
            TIMEOUT 7200)
    endif()

    add_test(
        NAME test_barrier_wan
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_barrier_wan.sh"
                "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(test_barrier_wan PROPERTIES RUN_SERIAL TRUE)

    add_test(
        NAME test_q2_deadline
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_q2_deadline.sh"
                "${CMAKE_CURRENT_BINARY_DIR}")
    if(NOT SIEVE_BENCH_SWITCHES)
        set_tests_properties(test_run_local test_sustained test_interop_verify
            test_barrier_wan test_q2_deadline PROPERTIES DISABLED TRUE)
        if(Python3_Interpreter_FOUND)
            set_tests_properties(test_notice_e2e test_notice_e2e_tls
                test_a3_wave_start test_admission_cutoff test_notice_load
                PROPERTIES DISABLED TRUE)
        endif()
    endif()
endif()

if(SIEVE_CT_TEST)
    include(CheckIncludeFile)
    check_include_file("valgrind/memcheck.h" SIEVE_HAVE_VALGRIND_MEMCHECK_H)
    if(NOT SIEVE_HAVE_VALGRIND_MEMCHECK_H)
        message(FATAL_ERROR
            "SIEVE_CT_TEST=ON requires <valgrind/memcheck.h>")
    endif()
    enable_testing()
    find_program(SIEVE_VALGRIND_EXECUTABLE valgrind)
    foreach(PARAM_SET IN ITEMS 44 65 87)
        set(CT_TARGET "test_ct_${PARAM_SET}")
        add_executable(${CT_TARGET} tests/test_ct.c)
        target_link_libraries(${CT_TARGET} PRIVATE sieve_${PARAM_SET} sieve_net)
        target_compile_options(${CT_TARGET} PRIVATE -O3 ${SIEVE_WARN_FLAGS})
        if(SIEVE_VALGRIND_EXECUTABLE)
            add_test(NAME ${CT_TARGET} COMMAND "${SIEVE_VALGRIND_EXECUTABLE}"
                     --error-exitcode=1 --track-origins=yes "$<TARGET_FILE:${CT_TARGET}>")
        else()
            add_test(NAME ${CT_TARGET} COMMAND ${CT_TARGET})
        endif()
    endforeach()
endif()

if(SIEVE_BUILD_LOCALITY)
    add_subdirectory(tools/locality)
endif()
