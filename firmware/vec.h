/* SPDX-License-Identifier: BSD-2-Clause
 *
 * TriXium vector unit driver: program upload at init, one VECRUN at a time
 *
 * This file is part of TriXium.
 *
 * Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
 *
 */

#ifndef VEC_H
#define VEC_H

#include <stdint.h>

void vec_init(void); // Upload the assembled programs (progs.h) into the instruction BRAM.
// Run a program at `pc` with up to 8 args; returns S6 (the conventional result scalar).
uint64_t vec_run(uint16_t pc, const int32_t *args, int n_args);
// The wrapping int32 sum of two K-segment partials, dst[i] = a[i] + b[i] over `beats` 32-byte
// scratchpad beats (byte offsets): PROG_REDUCE_ACC on the vector unit, the CPU without one.
void vec_reduce_acc(uint32_t a, uint32_t b, uint32_t dst, uint32_t beats);

#endif
