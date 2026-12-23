# Cross-compilation toolchain for AArch64 Linux with qemu-aarch64-static.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

find_program(SIEVE_AARCH64_GCC NAMES aarch64-linux-gnu-gcc REQUIRED)
set(CMAKE_C_COMPILER "${SIEVE_AARCH64_GCC}")
set(CMAKE_ASM_COMPILER "${SIEVE_AARCH64_GCC}")

# Link test and benchmark executables statically so qemu-aarch64-static runs
# directly without requiring an external dynamic-linker sysroot flag.
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")

find_program(SIEVE_QEMU_AARCH64 NAMES qemu-aarch64-static qemu-aarch64)
if(SIEVE_QEMU_AARCH64)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${SIEVE_QEMU_AARCH64}")
endif()

set(CMAKE_FIND_ROOT_PATH "/usr/aarch64-linux-gnu")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
