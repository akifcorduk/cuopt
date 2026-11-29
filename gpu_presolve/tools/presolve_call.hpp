/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Included first (compiler option -include) in the sources of a host tool that the device
// project builds with the device behind its presolve calls (gprs_presolve_device,
// gprs_ident_device): task T8 of the M2 spec declares gprs::tool_presolve() here and renames the
// calls. Created empty by the build rules (task T12).

#pragma once
