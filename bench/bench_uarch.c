/*
 * Microarchitecture ceiling probes: instruction latency and reciprocal
 * throughput for the instruction mixes of the hot kernels, and a
 * single-thread read/write/copy bandwidth sweep over working-set sizes.
 *
 * Latency: one dependent chain. Throughput: 12 independent chains.
 * The core clock is estimated from a dependent chain of 1-cycle scalar
 * adds, so "cycles" below are core cycles at the measured clock.
 */
#ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef void (*probe_fn)(long iters);

static double best_ns_per_iter(probe_fn f, long iters)
{
    double best = 1e30;
    int r;
    f(iters / 10);
    for (r = 0; r < 7; r++) {
        double t0 = now_ns();
        f(iters);
        double dt = (now_ns() - t0) / (double)iters;
        if (dt < best) {
            best = dt;
        }
    }
    return best;
}

#if defined(__x86_64__)
__attribute__((noinline)) static void p_freq(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t"
            "addq $1, %%rax\n\t" ::
                : "rax");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpaddd_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpaddd_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpaddd %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpaddd %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpaddd %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpaddd %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpaddd %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpaddd %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpaddd %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpaddd %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpaddd %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpaddd %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpaddd %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpaddd %%zmm15, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_vpmuludq_zmm_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpmuludq_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpmulld_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpmulld_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmulld %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmulld %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmulld %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmulld %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmulld %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmulld %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmulld %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmulld %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmulld %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmulld %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmulld %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmulld %%zmm15, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpshufd_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpshufd_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm1, %%zmm1\n\t"
            "vpshufd $0xb1, %%zmm2, %%zmm2\n\t"
            "vpshufd $0xb1, %%zmm3, %%zmm3\n\t"
            "vpshufd $0xb1, %%zmm4, %%zmm4\n\t"
            "vpshufd $0xb1, %%zmm5, %%zmm5\n\t"
            "vpshufd $0xb1, %%zmm6, %%zmm6\n\t"
            "vpshufd $0xb1, %%zmm7, %%zmm7\n\t"
            "vpshufd $0xb1, %%zmm8, %%zmm8\n\t"
            "vpshufd $0xb1, %%zmm9, %%zmm9\n\t"
            "vpshufd $0xb1, %%zmm10, %%zmm10\n\t"
            "vpshufd $0xb1, %%zmm11, %%zmm11\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm1, %%zmm1\n\t"
            "vpshufd $0xb1, %%zmm2, %%zmm2\n\t"
            "vpshufd $0xb1, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpsrlq_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpsrlq_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm1, %%zmm1\n\t"
            "vpsrlq $32, %%zmm2, %%zmm2\n\t"
            "vpsrlq $32, %%zmm3, %%zmm3\n\t"
            "vpsrlq $32, %%zmm4, %%zmm4\n\t"
            "vpsrlq $32, %%zmm5, %%zmm5\n\t"
            "vpsrlq $32, %%zmm6, %%zmm6\n\t"
            "vpsrlq $32, %%zmm7, %%zmm7\n\t"
            "vpsrlq $32, %%zmm8, %%zmm8\n\t"
            "vpsrlq $32, %%zmm9, %%zmm9\n\t"
            "vpsrlq $32, %%zmm10, %%zmm10\n\t"
            "vpsrlq $32, %%zmm11, %%zmm11\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm1, %%zmm1\n\t"
            "vpsrlq $32, %%zmm2, %%zmm2\n\t"
            "vpsrlq $32, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpermd_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpermd_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm1, %%zmm15, %%zmm1\n\t"
            "vpermd %%zmm2, %%zmm15, %%zmm2\n\t"
            "vpermd %%zmm3, %%zmm15, %%zmm3\n\t"
            "vpermd %%zmm4, %%zmm15, %%zmm4\n\t"
            "vpermd %%zmm5, %%zmm15, %%zmm5\n\t"
            "vpermd %%zmm6, %%zmm15, %%zmm6\n\t"
            "vpermd %%zmm7, %%zmm15, %%zmm7\n\t"
            "vpermd %%zmm8, %%zmm15, %%zmm8\n\t"
            "vpermd %%zmm9, %%zmm15, %%zmm9\n\t"
            "vpermd %%zmm10, %%zmm15, %%zmm10\n\t"
            "vpermd %%zmm11, %%zmm15, %%zmm11\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm1, %%zmm15, %%zmm1\n\t"
            "vpermd %%zmm2, %%zmm15, %%zmm2\n\t"
            "vpermd %%zmm3, %%zmm15, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_vpermt2d_zmm_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpermt2d_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm1\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm2\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm3\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm4\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm5\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm6\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm7\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm8\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm9\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm10\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm11\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm1\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm2\n\t"
            "vpermt2d %%zmm14, %%zmm15, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpminud_zmm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void x_vpminud_zmm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpminud %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpminud %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpminud %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpminud %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpminud %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpminud %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpminud %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpminud %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpminud %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpminud %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpminud %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpminud %%zmm15, %%zmm3, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f,avx512ifma"))) static void
x_vpmadd52luq_zmm_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f,avx512ifma"))) static void
x_vpmadd52luq_zmm_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm1\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm2\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm3\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm4\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm5\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm6\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm7\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm8\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm9\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm10\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm11\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm0\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm1\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm2\n\t"
            "vpmadd52luq %%zmm14, %%zmm15, %%zmm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpaddd_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpaddd_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpaddd %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpaddd %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpaddd %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpaddd %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpaddd %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpaddd %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpaddd %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpaddd %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpaddd %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpaddd %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpaddd %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpaddd %%ymm15, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpmuludq_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpmuludq_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmuludq %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmuludq %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmuludq %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmuludq %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmuludq %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmuludq %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmuludq %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmuludq %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpmulld_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpmulld_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmulld %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmulld %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmulld %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmulld %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmulld %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmulld %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmulld %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmulld %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmulld %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmulld %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpmulld %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmulld %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmulld %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmulld %%ymm15, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpshufd_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpshufd_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm1, %%ymm1\n\t"
            "vpshufd $0xb1, %%ymm2, %%ymm2\n\t"
            "vpshufd $0xb1, %%ymm3, %%ymm3\n\t"
            "vpshufd $0xb1, %%ymm4, %%ymm4\n\t"
            "vpshufd $0xb1, %%ymm5, %%ymm5\n\t"
            "vpshufd $0xb1, %%ymm6, %%ymm6\n\t"
            "vpshufd $0xb1, %%ymm7, %%ymm7\n\t"
            "vpshufd $0xb1, %%ymm8, %%ymm8\n\t"
            "vpshufd $0xb1, %%ymm9, %%ymm9\n\t"
            "vpshufd $0xb1, %%ymm10, %%ymm10\n\t"
            "vpshufd $0xb1, %%ymm11, %%ymm11\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm1, %%ymm1\n\t"
            "vpshufd $0xb1, %%ymm2, %%ymm2\n\t"
            "vpshufd $0xb1, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpsrlq_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpsrlq_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm1, %%ymm1\n\t"
            "vpsrlq $32, %%ymm2, %%ymm2\n\t"
            "vpsrlq $32, %%ymm3, %%ymm3\n\t"
            "vpsrlq $32, %%ymm4, %%ymm4\n\t"
            "vpsrlq $32, %%ymm5, %%ymm5\n\t"
            "vpsrlq $32, %%ymm6, %%ymm6\n\t"
            "vpsrlq $32, %%ymm7, %%ymm7\n\t"
            "vpsrlq $32, %%ymm8, %%ymm8\n\t"
            "vpsrlq $32, %%ymm9, %%ymm9\n\t"
            "vpsrlq $32, %%ymm10, %%ymm10\n\t"
            "vpsrlq $32, %%ymm11, %%ymm11\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm1, %%ymm1\n\t"
            "vpsrlq $32, %%ymm2, %%ymm2\n\t"
            "vpsrlq $32, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpermd_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpermd_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm1, %%ymm15, %%ymm1\n\t"
            "vpermd %%ymm2, %%ymm15, %%ymm2\n\t"
            "vpermd %%ymm3, %%ymm15, %%ymm3\n\t"
            "vpermd %%ymm4, %%ymm15, %%ymm4\n\t"
            "vpermd %%ymm5, %%ymm15, %%ymm5\n\t"
            "vpermd %%ymm6, %%ymm15, %%ymm6\n\t"
            "vpermd %%ymm7, %%ymm15, %%ymm7\n\t"
            "vpermd %%ymm8, %%ymm15, %%ymm8\n\t"
            "vpermd %%ymm9, %%ymm15, %%ymm9\n\t"
            "vpermd %%ymm10, %%ymm15, %%ymm10\n\t"
            "vpermd %%ymm11, %%ymm15, %%ymm11\n\t"
            "vpermd %%ymm0, %%ymm15, %%ymm0\n\t"
            "vpermd %%ymm1, %%ymm15, %%ymm1\n\t"
            "vpermd %%ymm2, %%ymm15, %%ymm2\n\t"
            "vpermd %%ymm3, %%ymm15, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpminud_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpminud_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpminud %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpminud %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpminud %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpminud %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpminud %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpminud %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpminud %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpminud %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpminud %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpminud %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpminud %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpminud %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpminud %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpminud %%ymm15, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpblendd_ymm_lat(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void x_vpblendd_ymm_tp(
    long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm3, %%ymm3\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline)) static void x_imul_r64_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rax\n\t" ::
                : "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9",
                  "r10", "r11", "r12", "r13");
    }
}

__attribute__((noinline)) static void x_imul_r64_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rbx\n\t"
            "imulq %%r15, %%rcx\n\t"
            "imulq %%r15, %%rdx\n\t"
            "imulq %%r15, %%rsi\n\t"
            "imulq %%r15, %%rdi\n\t"
            "imulq %%r15, %%r8\n\t"
            "imulq %%r15, %%r9\n\t"
            "imulq %%r15, %%r10\n\t"
            "imulq %%r15, %%r11\n\t"
            "imulq %%r15, %%r12\n\t"
            "imulq %%r15, %%r13\n\t"
            "imulq %%r15, %%rax\n\t"
            "imulq %%r15, %%rbx\n\t"
            "imulq %%r15, %%rcx\n\t"
            "imulq %%r15, %%rdx\n\t" ::
                : "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9",
                  "r10", "r11", "r12", "r13");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_shufd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm1, %%zmm1\n\t"
            "vpshufd $0xb1, %%zmm2, %%zmm2\n\t"
            "vpshufd $0xb1, %%zmm3, %%zmm3\n\t"
            "vpshufd $0xb1, %%zmm4, %%zmm4\n\t"
            "vpshufd $0xb1, %%zmm5, %%zmm5\n\t"
            "vpshufd $0xb1, %%zmm6, %%zmm6\n\t"
            "vpshufd $0xb1, %%zmm7, %%zmm7\n\t"
            "vpshufd $0xb1, %%zmm8, %%zmm8\n\t"
            "vpshufd $0xb1, %%zmm9, %%zmm9\n\t"
            "vpshufd $0xb1, %%zmm10, %%zmm10\n\t"
            "vpshufd $0xb1, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_blendmd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpblendmd %%zmm15, %%zmm0, %%zmm0%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm1, %%zmm1%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm2, %%zmm2%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm3, %%zmm3%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm4, %%zmm4%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm5, %%zmm5%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm6, %%zmm6%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm7, %%zmm7%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm8, %%zmm8%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm9, %%zmm9%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm10, %%zmm10%{%%k1%}\n\t"
            "vpblendmd %%zmm15, %%zmm11, %%zmm11%{%%k1%}\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_mshufd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm0%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm1%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm2%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm3%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm4%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm5%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm6%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm7%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm8%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm9%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm10%{%%k1%}\n\t"
            "vpshufd $0xb1, %%zmm15, %%zmm11%{%%k1%}\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_paddd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpaddd %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpaddd %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpaddd %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpaddd %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpaddd %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpaddd %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpaddd %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpaddd %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpaddd %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpaddd %%zmm15, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_mulld_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmulld %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmulld %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmulld %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmulld %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmulld %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmulld %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmulld %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmulld %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmulld %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmulld %%zmm15, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_srlq_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpsrlq $32, %%zmm0, %%zmm0\n\t"
            "vpsrlq $32, %%zmm1, %%zmm1\n\t"
            "vpsrlq $32, %%zmm2, %%zmm2\n\t"
            "vpsrlq $32, %%zmm3, %%zmm3\n\t"
            "vpsrlq $32, %%zmm4, %%zmm4\n\t"
            "vpsrlq $32, %%zmm5, %%zmm5\n\t"
            "vpsrlq $32, %%zmm6, %%zmm6\n\t"
            "vpsrlq $32, %%zmm7, %%zmm7\n\t"
            "vpsrlq $32, %%zmm8, %%zmm8\n\t"
            "vpsrlq $32, %%zmm9, %%zmm9\n\t"
            "vpsrlq $32, %%zmm10, %%zmm10\n\t"
            "vpsrlq $32, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_minud_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpminud %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpminud %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpminud %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpminud %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpminud %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpminud %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpminud %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpminud %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpminud %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpminud %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpminud %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpminud %%zmm15, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_muludq_vpermd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmuludq %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmuludq %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmuludq %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmuludq %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmuludq %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmuludq %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmuludq %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmuludq %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmuludq %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmuludq %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmuludq %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpermd %%zmm0, %%zmm15, %%zmm0\n\t"
            "vpermd %%zmm1, %%zmm15, %%zmm1\n\t"
            "vpermd %%zmm2, %%zmm15, %%zmm2\n\t"
            "vpermd %%zmm3, %%zmm15, %%zmm3\n\t"
            "vpermd %%zmm4, %%zmm15, %%zmm4\n\t"
            "vpermd %%zmm5, %%zmm15, %%zmm5\n\t"
            "vpermd %%zmm6, %%zmm15, %%zmm6\n\t"
            "vpermd %%zmm7, %%zmm15, %%zmm7\n\t"
            "vpermd %%zmm8, %%zmm15, %%zmm8\n\t"
            "vpermd %%zmm9, %%zmm15, %%zmm9\n\t"
            "vpermd %%zmm10, %%zmm15, %%zmm10\n\t"
            "vpermd %%zmm11, %%zmm15, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_shufd_paddd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm1, %%zmm1\n\t"
            "vpshufd $0xb1, %%zmm2, %%zmm2\n\t"
            "vpshufd $0xb1, %%zmm3, %%zmm3\n\t"
            "vpshufd $0xb1, %%zmm4, %%zmm4\n\t"
            "vpshufd $0xb1, %%zmm5, %%zmm5\n\t"
            "vpshufd $0xb1, %%zmm6, %%zmm6\n\t"
            "vpshufd $0xb1, %%zmm7, %%zmm7\n\t"
            "vpshufd $0xb1, %%zmm8, %%zmm8\n\t"
            "vpshufd $0xb1, %%zmm9, %%zmm9\n\t"
            "vpshufd $0xb1, %%zmm10, %%zmm10\n\t"
            "vpshufd $0xb1, %%zmm11, %%zmm11\n\t"
            "vpaddd %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpaddd %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpaddd %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpaddd %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpaddd %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpaddd %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpaddd %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpaddd %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpaddd %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpaddd %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpaddd %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpaddd %%zmm15, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx512f"))) static void
x_mix_mulld_shufd_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmulld %%zmm15, %%zmm0, %%zmm0\n\t"
            "vpmulld %%zmm15, %%zmm1, %%zmm1\n\t"
            "vpmulld %%zmm15, %%zmm2, %%zmm2\n\t"
            "vpmulld %%zmm15, %%zmm3, %%zmm3\n\t"
            "vpmulld %%zmm15, %%zmm4, %%zmm4\n\t"
            "vpmulld %%zmm15, %%zmm5, %%zmm5\n\t"
            "vpmulld %%zmm15, %%zmm6, %%zmm6\n\t"
            "vpmulld %%zmm15, %%zmm7, %%zmm7\n\t"
            "vpmulld %%zmm15, %%zmm8, %%zmm8\n\t"
            "vpmulld %%zmm15, %%zmm9, %%zmm9\n\t"
            "vpmulld %%zmm15, %%zmm10, %%zmm10\n\t"
            "vpmulld %%zmm15, %%zmm11, %%zmm11\n\t"
            "vpshufd $0xb1, %%zmm0, %%zmm0\n\t"
            "vpshufd $0xb1, %%zmm1, %%zmm1\n\t"
            "vpshufd $0xb1, %%zmm2, %%zmm2\n\t"
            "vpshufd $0xb1, %%zmm3, %%zmm3\n\t"
            "vpshufd $0xb1, %%zmm4, %%zmm4\n\t"
            "vpshufd $0xb1, %%zmm5, %%zmm5\n\t"
            "vpshufd $0xb1, %%zmm6, %%zmm6\n\t"
            "vpshufd $0xb1, %%zmm7, %%zmm7\n\t"
            "vpshufd $0xb1, %%zmm8, %%zmm8\n\t"
            "vpshufd $0xb1, %%zmm9, %%zmm9\n\t"
            "vpshufd $0xb1, %%zmm10, %%zmm10\n\t"
            "vpshufd $0xb1, %%zmm11, %%zmm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void
x_mix_muludq_y_shufd_y_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmuludq %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmuludq %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmuludq %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmuludq %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmuludq %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmuludq %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmuludq %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmuludq %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpshufd $0xb1, %%ymm0, %%ymm0\n\t"
            "vpshufd $0xb1, %%ymm1, %%ymm1\n\t"
            "vpshufd $0xb1, %%ymm2, %%ymm2\n\t"
            "vpshufd $0xb1, %%ymm3, %%ymm3\n\t"
            "vpshufd $0xb1, %%ymm4, %%ymm4\n\t"
            "vpshufd $0xb1, %%ymm5, %%ymm5\n\t"
            "vpshufd $0xb1, %%ymm6, %%ymm6\n\t"
            "vpshufd $0xb1, %%ymm7, %%ymm7\n\t"
            "vpshufd $0xb1, %%ymm8, %%ymm8\n\t"
            "vpshufd $0xb1, %%ymm9, %%ymm9\n\t"
            "vpshufd $0xb1, %%ymm10, %%ymm10\n\t"
            "vpshufd $0xb1, %%ymm11, %%ymm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void
x_mix_muludq_y_blendd_y_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmuludq %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmuludq %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmuludq %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmuludq %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmuludq %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmuludq %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmuludq %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmuludq %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpblendd $0xaa, %%ymm15, %%ymm11, %%ymm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void
x_mix_muludq_y_srlq_y_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmuludq %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmuludq %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmuludq %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmuludq %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmuludq %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmuludq %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmuludq %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmuludq %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpsrlq $32, %%ymm0, %%ymm0\n\t"
            "vpsrlq $32, %%ymm1, %%ymm1\n\t"
            "vpsrlq $32, %%ymm2, %%ymm2\n\t"
            "vpsrlq $32, %%ymm3, %%ymm3\n\t"
            "vpsrlq $32, %%ymm4, %%ymm4\n\t"
            "vpsrlq $32, %%ymm5, %%ymm5\n\t"
            "vpsrlq $32, %%ymm6, %%ymm6\n\t"
            "vpsrlq $32, %%ymm7, %%ymm7\n\t"
            "vpsrlq $32, %%ymm8, %%ymm8\n\t"
            "vpsrlq $32, %%ymm9, %%ymm9\n\t"
            "vpsrlq $32, %%ymm10, %%ymm10\n\t"
            "vpsrlq $32, %%ymm11, %%ymm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

__attribute__((noinline, target("avx2"))) static void
x_mix_muludq_y_paddd_y_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "vpmuludq %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpmuludq %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpmuludq %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpmuludq %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpmuludq %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpmuludq %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpmuludq %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpmuludq %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpmuludq %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpmuludq %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpmuludq %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpmuludq %%ymm15, %%ymm11, %%ymm11\n\t"
            "vpaddd %%ymm15, %%ymm0, %%ymm0\n\t"
            "vpaddd %%ymm15, %%ymm1, %%ymm1\n\t"
            "vpaddd %%ymm15, %%ymm2, %%ymm2\n\t"
            "vpaddd %%ymm15, %%ymm3, %%ymm3\n\t"
            "vpaddd %%ymm15, %%ymm4, %%ymm4\n\t"
            "vpaddd %%ymm15, %%ymm5, %%ymm5\n\t"
            "vpaddd %%ymm15, %%ymm6, %%ymm6\n\t"
            "vpaddd %%ymm15, %%ymm7, %%ymm7\n\t"
            "vpaddd %%ymm15, %%ymm8, %%ymm8\n\t"
            "vpaddd %%ymm15, %%ymm9, %%ymm9\n\t"
            "vpaddd %%ymm15, %%ymm10, %%ymm10\n\t"
            "vpaddd %%ymm15, %%ymm11, %%ymm11\n\t" ::
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                  "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
                  "xmm13", "xmm14", "xmm15");
    }
}

static const struct {
    const char *name;
    int lat;
    probe_fn fn;
    const char *feat;
} probes[] = {
    {"vpaddd.zmm", 1, x_vpaddd_zmm_lat, "avx512f"},
    {"vpaddd.zmm", 0, x_vpaddd_zmm_tp, "avx512f"},
    {"vpmuludq.zmm", 1, x_vpmuludq_zmm_lat, "avx512f"},
    {"vpmuludq.zmm", 0, x_vpmuludq_zmm_tp, "avx512f"},
    {"vpmulld.zmm", 1, x_vpmulld_zmm_lat, "avx512f"},
    {"vpmulld.zmm", 0, x_vpmulld_zmm_tp, "avx512f"},
    {"vpshufd.zmm", 1, x_vpshufd_zmm_lat, "avx512f"},
    {"vpshufd.zmm", 0, x_vpshufd_zmm_tp, "avx512f"},
    {"vpsrlq.zmm", 1, x_vpsrlq_zmm_lat, "avx512f"},
    {"vpsrlq.zmm", 0, x_vpsrlq_zmm_tp, "avx512f"},
    {"vpermd.zmm", 1, x_vpermd_zmm_lat, "avx512f"},
    {"vpermd.zmm", 0, x_vpermd_zmm_tp, "avx512f"},
    {"vpermt2d.zmm", 1, x_vpermt2d_zmm_lat, "avx512f"},
    {"vpermt2d.zmm", 0, x_vpermt2d_zmm_tp, "avx512f"},
    {"vpminud.zmm", 1, x_vpminud_zmm_lat, "avx512f"},
    {"vpminud.zmm", 0, x_vpminud_zmm_tp, "avx512f"},
    {"vpmadd52luq.zmm", 1, x_vpmadd52luq_zmm_lat, "avx512ifma"},
    {"vpmadd52luq.zmm", 0, x_vpmadd52luq_zmm_tp, "avx512ifma"},
    {"vpaddd.ymm", 1, x_vpaddd_ymm_lat, "avx2"},
    {"vpaddd.ymm", 0, x_vpaddd_ymm_tp, "avx2"},
    {"vpmuludq.ymm", 1, x_vpmuludq_ymm_lat, "avx2"},
    {"vpmuludq.ymm", 0, x_vpmuludq_ymm_tp, "avx2"},
    {"vpmulld.ymm", 1, x_vpmulld_ymm_lat, "avx2"},
    {"vpmulld.ymm", 0, x_vpmulld_ymm_tp, "avx2"},
    {"vpshufd.ymm", 1, x_vpshufd_ymm_lat, "avx2"},
    {"vpshufd.ymm", 0, x_vpshufd_ymm_tp, "avx2"},
    {"vpsrlq.ymm", 1, x_vpsrlq_ymm_lat, "avx2"},
    {"vpsrlq.ymm", 0, x_vpsrlq_ymm_tp, "avx2"},
    {"vpermd.ymm", 1, x_vpermd_ymm_lat, "avx2"},
    {"vpermd.ymm", 0, x_vpermd_ymm_tp, "avx2"},
    {"vpminud.ymm", 1, x_vpminud_ymm_lat, "avx2"},
    {"vpminud.ymm", 0, x_vpminud_ymm_tp, "avx2"},
    {"vpblendd.ymm", 1, x_vpblendd_ymm_lat, "avx2"},
    {"vpblendd.ymm", 0, x_vpblendd_ymm_tp, "avx2"},
    {"imul.r64", 1, x_imul_r64_lat, ""},
    {"imul.r64", 0, x_imul_r64_tp, ""},
    {"mix.muludq+shufd", 0, x_mix_muludq_shufd_tp, "avx512f"},
    {"mix.muludq+blendmd", 0, x_mix_muludq_blendmd_tp, "avx512f"},
    {"mix.muludq+mshufd", 0, x_mix_muludq_mshufd_tp, "avx512f"},
    {"mix.muludq+paddd", 0, x_mix_muludq_paddd_tp, "avx512f"},
    {"mix.muludq+mulld", 0, x_mix_muludq_mulld_tp, "avx512f"},
    {"mix.muludq+srlq", 0, x_mix_muludq_srlq_tp, "avx512f"},
    {"mix.muludq+minud", 0, x_mix_muludq_minud_tp, "avx512f"},
    {"mix.muludq+vpermd", 0, x_mix_muludq_vpermd_tp, "avx512f"},
    {"mix.shufd+paddd", 0, x_mix_shufd_paddd_tp, "avx512f"},
    {"mix.mulld+shufd", 0, x_mix_mulld_shufd_tp, "avx512f"},
    {"mix.muludq.y+shufd.y", 0, x_mix_muludq_y_shufd_y_tp, "avx2"},
    {"mix.muludq.y+blendd.y", 0, x_mix_muludq_y_blendd_y_tp, "avx2"},
    {"mix.muludq.y+srlq.y", 0, x_mix_muludq_y_srlq_y_tp, "avx2"},
    {"mix.muludq.y+paddd.y", 0, x_mix_muludq_y_paddd_y_tp, "avx2"},
};
static int feat_ok(const char *f)
{
    if (f[0] == '\0') {
        return 1;
    }
    __builtin_cpu_init();
    if (strcmp(f, "avx2") == 0) {
        return __builtin_cpu_supports("avx2");
    }
    if (strcmp(f, "avx512f") == 0) {
        return __builtin_cpu_supports("avx512f");
    }
    if (strcmp(f, "avx512ifma") == 0) {
        return __builtin_cpu_supports("avx512ifma");
    }
    return 0;
}

#elif defined(__aarch64__)
__attribute__((noinline)) static void p_freq(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t"
            "add x0, x0, #1\n\t" ::
                : "x0");
    }
}

__attribute__((noinline)) static void a_add_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_add_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v1.4s, v1.4s, v31.4s\n\t"
            "add v2.4s, v2.4s, v31.4s\n\t"
            "add v3.4s, v3.4s, v31.4s\n\t"
            "add v4.4s, v4.4s, v31.4s\n\t"
            "add v5.4s, v5.4s, v31.4s\n\t"
            "add v6.4s, v6.4s, v31.4s\n\t"
            "add v7.4s, v7.4s, v31.4s\n\t"
            "add v8.4s, v8.4s, v31.4s\n\t"
            "add v9.4s, v9.4s, v31.4s\n\t"
            "add v10.4s, v10.4s, v31.4s\n\t"
            "add v11.4s, v11.4s, v31.4s\n\t"
            "add v0.4s, v0.4s, v31.4s\n\t"
            "add v1.4s, v1.4s, v31.4s\n\t"
            "add v2.4s, v2.4s, v31.4s\n\t"
            "add v3.4s, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_mul_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_mul_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v1.4s, v1.4s, v31.4s\n\t"
            "mul v2.4s, v2.4s, v31.4s\n\t"
            "mul v3.4s, v3.4s, v31.4s\n\t"
            "mul v4.4s, v4.4s, v31.4s\n\t"
            "mul v5.4s, v5.4s, v31.4s\n\t"
            "mul v6.4s, v6.4s, v31.4s\n\t"
            "mul v7.4s, v7.4s, v31.4s\n\t"
            "mul v8.4s, v8.4s, v31.4s\n\t"
            "mul v9.4s, v9.4s, v31.4s\n\t"
            "mul v10.4s, v10.4s, v31.4s\n\t"
            "mul v11.4s, v11.4s, v31.4s\n\t"
            "mul v0.4s, v0.4s, v31.4s\n\t"
            "mul v1.4s, v1.4s, v31.4s\n\t"
            "mul v2.4s, v2.4s, v31.4s\n\t"
            "mul v3.4s, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umull_2d_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umull_2d_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v1.2d, v1.2s, v31.2s\n\t"
            "umull v2.2d, v2.2s, v31.2s\n\t"
            "umull v3.2d, v3.2s, v31.2s\n\t"
            "umull v4.2d, v4.2s, v31.2s\n\t"
            "umull v5.2d, v5.2s, v31.2s\n\t"
            "umull v6.2d, v6.2s, v31.2s\n\t"
            "umull v7.2d, v7.2s, v31.2s\n\t"
            "umull v8.2d, v8.2s, v31.2s\n\t"
            "umull v9.2d, v9.2s, v31.2s\n\t"
            "umull v10.2d, v10.2s, v31.2s\n\t"
            "umull v11.2d, v11.2s, v31.2s\n\t"
            "umull v0.2d, v0.2s, v31.2s\n\t"
            "umull v1.2d, v1.2s, v31.2s\n\t"
            "umull v2.2d, v2.2s, v31.2s\n\t"
            "umull v3.2d, v3.2s, v31.2s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umull2_2d_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umull2_2d_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v1.2d, v1.4s, v31.4s\n\t"
            "umull2 v2.2d, v2.4s, v31.4s\n\t"
            "umull2 v3.2d, v3.4s, v31.4s\n\t"
            "umull2 v4.2d, v4.4s, v31.4s\n\t"
            "umull2 v5.2d, v5.4s, v31.4s\n\t"
            "umull2 v6.2d, v6.4s, v31.4s\n\t"
            "umull2 v7.2d, v7.4s, v31.4s\n\t"
            "umull2 v8.2d, v8.4s, v31.4s\n\t"
            "umull2 v9.2d, v9.4s, v31.4s\n\t"
            "umull2 v10.2d, v10.4s, v31.4s\n\t"
            "umull2 v11.2d, v11.4s, v31.4s\n\t"
            "umull2 v0.2d, v0.4s, v31.4s\n\t"
            "umull2 v1.2d, v1.4s, v31.4s\n\t"
            "umull2 v2.2d, v2.4s, v31.4s\n\t"
            "umull2 v3.2d, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umlal_2d_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umlal_2d_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v1.2d, v30.2s, v31.2s\n\t"
            "umlal v2.2d, v30.2s, v31.2s\n\t"
            "umlal v3.2d, v30.2s, v31.2s\n\t"
            "umlal v4.2d, v30.2s, v31.2s\n\t"
            "umlal v5.2d, v30.2s, v31.2s\n\t"
            "umlal v6.2d, v30.2s, v31.2s\n\t"
            "umlal v7.2d, v30.2s, v31.2s\n\t"
            "umlal v8.2d, v30.2s, v31.2s\n\t"
            "umlal v9.2d, v30.2s, v31.2s\n\t"
            "umlal v10.2d, v30.2s, v31.2s\n\t"
            "umlal v11.2d, v30.2s, v31.2s\n\t"
            "umlal v0.2d, v30.2s, v31.2s\n\t"
            "umlal v1.2d, v30.2s, v31.2s\n\t"
            "umlal v2.2d, v30.2s, v31.2s\n\t"
            "umlal v3.2d, v30.2s, v31.2s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_sqdmulh_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_sqdmulh_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v1.4s, v1.4s, v31.4s\n\t"
            "sqdmulh v2.4s, v2.4s, v31.4s\n\t"
            "sqdmulh v3.4s, v3.4s, v31.4s\n\t"
            "sqdmulh v4.4s, v4.4s, v31.4s\n\t"
            "sqdmulh v5.4s, v5.4s, v31.4s\n\t"
            "sqdmulh v6.4s, v6.4s, v31.4s\n\t"
            "sqdmulh v7.4s, v7.4s, v31.4s\n\t"
            "sqdmulh v8.4s, v8.4s, v31.4s\n\t"
            "sqdmulh v9.4s, v9.4s, v31.4s\n\t"
            "sqdmulh v10.4s, v10.4s, v31.4s\n\t"
            "sqdmulh v11.4s, v11.4s, v31.4s\n\t"
            "sqdmulh v0.4s, v0.4s, v31.4s\n\t"
            "sqdmulh v1.4s, v1.4s, v31.4s\n\t"
            "sqdmulh v2.4s, v2.4s, v31.4s\n\t"
            "sqdmulh v3.4s, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_mls_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_mls_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v1.4s, v30.4s, v31.4s\n\t"
            "mls v2.4s, v30.4s, v31.4s\n\t"
            "mls v3.4s, v30.4s, v31.4s\n\t"
            "mls v4.4s, v30.4s, v31.4s\n\t"
            "mls v5.4s, v30.4s, v31.4s\n\t"
            "mls v6.4s, v30.4s, v31.4s\n\t"
            "mls v7.4s, v30.4s, v31.4s\n\t"
            "mls v8.4s, v30.4s, v31.4s\n\t"
            "mls v9.4s, v30.4s, v31.4s\n\t"
            "mls v10.4s, v30.4s, v31.4s\n\t"
            "mls v11.4s, v30.4s, v31.4s\n\t"
            "mls v0.4s, v30.4s, v31.4s\n\t"
            "mls v1.4s, v30.4s, v31.4s\n\t"
            "mls v2.4s, v30.4s, v31.4s\n\t"
            "mls v3.4s, v30.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_uzp1_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_uzp1_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v1.4s, v1.4s, v31.4s\n\t"
            "uzp1 v2.4s, v2.4s, v31.4s\n\t"
            "uzp1 v3.4s, v3.4s, v31.4s\n\t"
            "uzp1 v4.4s, v4.4s, v31.4s\n\t"
            "uzp1 v5.4s, v5.4s, v31.4s\n\t"
            "uzp1 v6.4s, v6.4s, v31.4s\n\t"
            "uzp1 v7.4s, v7.4s, v31.4s\n\t"
            "uzp1 v8.4s, v8.4s, v31.4s\n\t"
            "uzp1 v9.4s, v9.4s, v31.4s\n\t"
            "uzp1 v10.4s, v10.4s, v31.4s\n\t"
            "uzp1 v11.4s, v11.4s, v31.4s\n\t"
            "uzp1 v0.4s, v0.4s, v31.4s\n\t"
            "uzp1 v1.4s, v1.4s, v31.4s\n\t"
            "uzp1 v2.4s, v2.4s, v31.4s\n\t"
            "uzp1 v3.4s, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_tbl_16b_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_tbl_16b_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v1.16b, {v1.16b}, v31.16b\n\t"
            "tbl v2.16b, {v2.16b}, v31.16b\n\t"
            "tbl v3.16b, {v3.16b}, v31.16b\n\t"
            "tbl v4.16b, {v4.16b}, v31.16b\n\t"
            "tbl v5.16b, {v5.16b}, v31.16b\n\t"
            "tbl v6.16b, {v6.16b}, v31.16b\n\t"
            "tbl v7.16b, {v7.16b}, v31.16b\n\t"
            "tbl v8.16b, {v8.16b}, v31.16b\n\t"
            "tbl v9.16b, {v9.16b}, v31.16b\n\t"
            "tbl v10.16b, {v10.16b}, v31.16b\n\t"
            "tbl v11.16b, {v11.16b}, v31.16b\n\t"
            "tbl v0.16b, {v0.16b}, v31.16b\n\t"
            "tbl v1.16b, {v1.16b}, v31.16b\n\t"
            "tbl v2.16b, {v2.16b}, v31.16b\n\t"
            "tbl v3.16b, {v3.16b}, v31.16b\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umin_4s_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_umin_4s_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v1.4s, v1.4s, v31.4s\n\t"
            "umin v2.4s, v2.4s, v31.4s\n\t"
            "umin v3.4s, v3.4s, v31.4s\n\t"
            "umin v4.4s, v4.4s, v31.4s\n\t"
            "umin v5.4s, v5.4s, v31.4s\n\t"
            "umin v6.4s, v6.4s, v31.4s\n\t"
            "umin v7.4s, v7.4s, v31.4s\n\t"
            "umin v8.4s, v8.4s, v31.4s\n\t"
            "umin v9.4s, v9.4s, v31.4s\n\t"
            "umin v10.4s, v10.4s, v31.4s\n\t"
            "umin v11.4s, v11.4s, v31.4s\n\t"
            "umin v0.4s, v0.4s, v31.4s\n\t"
            "umin v1.4s, v1.4s, v31.4s\n\t"
            "umin v2.4s, v2.4s, v31.4s\n\t"
            "umin v3.4s, v3.4s, v31.4s\n\t" ::
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11");
    }
}

__attribute__((noinline)) static void a_mul_x64_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x0, x0, x28\n\t" ::
                : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
                  "x9", "x10", "x11");
    }
}

__attribute__((noinline)) static void a_mul_x64_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "mul x0, x0, x28\n\t"
            "mul x1, x1, x28\n\t"
            "mul x2, x2, x28\n\t"
            "mul x3, x3, x28\n\t"
            "mul x4, x4, x28\n\t"
            "mul x5, x5, x28\n\t"
            "mul x6, x6, x28\n\t"
            "mul x7, x7, x28\n\t"
            "mul x8, x8, x28\n\t"
            "mul x9, x9, x28\n\t"
            "mul x10, x10, x28\n\t"
            "mul x11, x11, x28\n\t"
            "mul x0, x0, x28\n\t"
            "mul x1, x1, x28\n\t"
            "mul x2, x2, x28\n\t"
            "mul x3, x3, x28\n\t" ::
                : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
                  "x9", "x10", "x11");
    }
}

__attribute__((noinline)) static void a_umulh_x64_lat(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x0, x0, x28\n\t" ::
                : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
                  "x9", "x10", "x11");
    }
}

__attribute__((noinline)) static void a_umulh_x64_tp(long iters)
{
    long i;
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "umulh x0, x0, x28\n\t"
            "umulh x1, x1, x28\n\t"
            "umulh x2, x2, x28\n\t"
            "umulh x3, x3, x28\n\t"
            "umulh x4, x4, x28\n\t"
            "umulh x5, x5, x28\n\t"
            "umulh x6, x6, x28\n\t"
            "umulh x7, x7, x28\n\t"
            "umulh x8, x8, x28\n\t"
            "umulh x9, x9, x28\n\t"
            "umulh x10, x10, x28\n\t"
            "umulh x11, x11, x28\n\t"
            "umulh x0, x0, x28\n\t"
            "umulh x1, x1, x28\n\t"
            "umulh x2, x2, x28\n\t"
            "umulh x3, x3, x28\n\t" ::
                : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
                  "x9", "x10", "x11");
    }
}

static const struct {
    const char *name;
    int lat;
    probe_fn fn;
    const char *feat;
} probes[] = {
    {"add.4s", 1, a_add_4s_lat, ""},
    {"add.4s", 0, a_add_4s_tp, ""},
    {"mul.4s", 1, a_mul_4s_lat, ""},
    {"mul.4s", 0, a_mul_4s_tp, ""},
    {"umull.2d", 1, a_umull_2d_lat, ""},
    {"umull.2d", 0, a_umull_2d_tp, ""},
    {"umull2.2d", 1, a_umull2_2d_lat, ""},
    {"umull2.2d", 0, a_umull2_2d_tp, ""},
    {"umlal.2d", 1, a_umlal_2d_lat, ""},
    {"umlal.2d", 0, a_umlal_2d_tp, ""},
    {"sqdmulh.4s", 1, a_sqdmulh_4s_lat, ""},
    {"sqdmulh.4s", 0, a_sqdmulh_4s_tp, ""},
    {"mls.4s", 1, a_mls_4s_lat, ""},
    {"mls.4s", 0, a_mls_4s_tp, ""},
    {"uzp1.4s", 1, a_uzp1_4s_lat, ""},
    {"uzp1.4s", 0, a_uzp1_4s_tp, ""},
    {"tbl.16b", 1, a_tbl_16b_lat, ""},
    {"tbl.16b", 0, a_tbl_16b_tp, ""},
    {"umin.4s", 1, a_umin_4s_lat, ""},
    {"umin.4s", 0, a_umin_4s_tp, ""},
    {"mul.x64", 1, a_mul_x64_lat, ""},
    {"mul.x64", 0, a_mul_x64_tp, ""},
    {"umulh.x64", 1, a_umulh_x64_lat, ""},
    {"umulh.x64", 0, a_umulh_x64_tp, ""},
};
static int feat_ok(const char *f)
{
    (void)f;
    return 1;
}
#endif

/* Bandwidth sweep: 64-bit words, loops the compiler vectorizes. */
__attribute__((noinline)) static uint64_t bw_read(const uint64_t *a,
                                                  size_t n)
{
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0,
             s7 = 0;
    size_t i;
    for (i = 0; i + 8 <= n; i += 8) {
        s0 += a[i];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
        s4 += a[i + 4];
        s5 += a[i + 5];
        s6 += a[i + 6];
        s7 += a[i + 7];
    }
    return s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7;
}

__attribute__((noinline)) static void bw_write(uint64_t *a, size_t n,
                                               uint64_t v)
{
    size_t i;
    for (i = 0; i < n; i++) {
        a[i] = v;
    }
}

__attribute__((noinline)) static void bw_copy(uint64_t *d,
                                              const uint64_t *s, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        d[i] = s[i];
    }
}

static void bandwidth_sweep(void)
{
    static const size_t kib[] = {
        16,   32,   48,   64,    128,   256,   512,   768,    1024,
        2048, 4096, 8192, 16384, 24576, 32768, 65536, 262144, 1048576};
    size_t k;
    printf("bandwidth,size_kib,read_GBps,write_GBps,copy_GBps\n");
    for (k = 0; k < sizeof(kib) / sizeof(kib[0]); k++) {
        size_t bytes = kib[k] * 1024U;
        size_t n = bytes / 8U;
        uint64_t *a = aligned_alloc(4096, bytes);
        uint64_t *b = aligned_alloc(4096, bytes);
        double target = 2e8, best_r = 1e30, best_w = 1e30, best_c = 1e30;
        long reps = (long)(target / (double)bytes) + 1;
        long r;
        int t;
        volatile uint64_t sink = 0;
        memset(a, 1, bytes);
        memset(b, 2, bytes);
        for (t = 0; t < 5; t++) {
            double t0 = now_ns();
            for (r = 0; r < reps; r++) {
                sink += bw_read(a, n);
                __asm__ volatile("" ::: "memory");
            }
            double dt = (now_ns() - t0) / (double)reps;
            if (dt < best_r)
                best_r = dt;
            t0 = now_ns();
            for (r = 0; r < reps; r++) {
                bw_write(a, n, (uint64_t)r);
                __asm__ volatile("" ::: "memory");
            }
            dt = (now_ns() - t0) / (double)reps;
            if (dt < best_w)
                best_w = dt;
            t0 = now_ns();
            for (r = 0; r < reps; r++) {
                bw_copy(b, a, n);
                __asm__ volatile("" ::: "memory");
            }
            dt = (now_ns() - t0) / (double)reps;
            if (dt < best_c)
                best_c = dt;
        }
        printf("bandwidth,%zu,%.1f,%.1f,%.1f\n", kib[k],
               (double)bytes / best_r, (double)bytes / best_w,
               2.0 * (double)bytes / best_c);
        free(a);
        free(b);
        (void)sink;
    }
}

int main(int argc, char **argv)
{
    double ghz;
    size_t i;
    long iters = 2000000;
    ghz = (double)16 / best_ns_per_iter(p_freq, iters * 4);
    printf("clock_GHz,%.3f\n", ghz);
    printf("probe,kind,ns_per_instr,cycles_per_instr\n");
    for (i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        double ns;
        if (!feat_ok(probes[i].feat)) {
            continue;
        }
        ns = best_ns_per_iter(probes[i].fn, iters) /
             (strncmp(probes[i].name, "mix.", 4) == 0 ? 24.0 : 16.0);
        printf("%s,%s,%.4f,%.3f\n", probes[i].name,
               probes[i].lat ? "latency" : "recip_tput", ns, ns * ghz);
    }
    if (argc < 2 || strcmp(argv[1], "nobw") != 0) {
        bandwidth_sweep();
    }
    return 0;
}
