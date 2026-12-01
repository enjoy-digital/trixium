/* SPDX-License-Identifier: BSD-2-Clause
 *
 * TriXium vector unit driver
 *
 * This file is part of TriXium.
 *
 * Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
 *
 */

#include <stdio.h>

#include <generated/csr.h>
#include <generated/soc.h>

#include "vec.h"
#include "engine.h"
#include "perf.h"
#include "progs.h"

// The microcode encoding must be the bitstream's (model/asm.py). The Makefile
// regenerates progs.h per build tree; this catches a stale header at build time.
#ifndef TRIXIUM_VEC_VREGS
#define TRIXIUM_VEC_VREGS 16           // No vector unit in the bitstream: the programs are not run.
#endif
#if TRIXIUM_PROGS_VREGS != TRIXIUM_VEC_VREGS
#error "progs.h was emitted for a different vector register count than this bitstream"
#endif

/* Programs */
/*----------*/

uint32_t vec_poll_spins, vec_poll_waits;   // The firmware's poll statistics (perf.c), unit or not.

#ifdef CSR_TRIXIUM_VECUNIT_PROG_ADDR

void vec_init(void)
{
    trixium_vecunit_prog_adr_write(0);
    for (unsigned i = 0; i < sizeof(trixium_progs)/sizeof(trixium_progs[0]); i++)
        trixium_vecunit_prog_write(trixium_progs[i]);
}

/* Run */
/*-----*/

uint64_t vec_run(uint16_t pc, const int32_t *args, int n_args)
{
    static void (* const wr[8])(uint32_t) = {
        trixium_vecunit_arg0_write, trixium_vecunit_arg1_write,
        trixium_vecunit_arg2_write, trixium_vecunit_arg3_write,
        trixium_vecunit_arg4_write, trixium_vecunit_arg5_write,
        trixium_vecunit_arg6_write, trixium_vecunit_arg7_write,
    };
    uint32_t done = trixium_vecunit_done_count_read();
    for (int i = 0; i < n_args; i++)
        wr[i]((uint32_t)args[i]);
    trixium_vecunit_pc_write(pc);
    trixium_vecunit_submit_write(1);
    // Spin-capped like engine_run/seq_run: a program that never finishes says so instead of
    // silently hanging. The status CSR's bad_op field names a corrupted/unknown instruction.
    uint32_t spins = 0, reports = 0;
    vec_poll_waits++;
    while (trixium_vecunit_done_count_read() == done) {
        vec_poll_spins++;
        if (++spins < 400000u)
            continue;
        spins = 0;
        printf("VECSTALL pc=%u status=%02lx\n",
               pc, (unsigned long)trixium_vecunit_status_read());
        if (++reports == 8) {
            puts("VECSTALL: giving up (results from here are garbage).");
            engine_wedged = 1; // One flag: the generation aborts and engine_recover runs.
            break;
        }
    }
    return trixium_vecunit_res6_read();
}

#else // No vector unit in this bitstream (a hybrid-only build): nothing to upload; a program
      // run is a firmware bug (infer_init refuses the models that need one).

void vec_init(void) {}

uint64_t vec_run(uint16_t pc, const int32_t *args, int n_args)
{
    (void)args; (void)n_args;
    printf("VEC: program %u on a bitstream without a vector unit\n", pc);
    engine_wedged = 1;
    return 0;
}

#endif // CSR_TRIXIUM_VECUNIT_PROG_ADDR

void vec_reduce_acc(uint32_t a, uint32_t b, uint32_t dst, uint32_t beats)
{
#ifdef CSR_TRIXIUM_VECUNIT_PROG_ADDR
    int32_t args[4] = {(int32_t)a, (int32_t)b, (int32_t)dst, (int32_t)beats};
    vec_run(PROG_REDUCE_ACC, args, 4);
#else
    volatile uint32_t *pa = (volatile uint32_t *)(SCRATCHPAD_BASE + a);
    volatile uint32_t *pb = (volatile uint32_t *)(SCRATCHPAD_BASE + b);
    volatile uint32_t *pd = (volatile uint32_t *)(SCRATCHPAD_BASE + dst);
    for (uint32_t i = 0; i < 8u*beats; i++)
        pd[i] = pa[i] + pb[i];          // uint32: the wrapping int32 sum
#endif
}

