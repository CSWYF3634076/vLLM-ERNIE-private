# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select the release media rules for the loop-based Omni Flash export."""


def uses_release_preprocessing(config) -> bool:
    iterations = getattr(config, "loop_num_iterations", None)
    return isinstance(iterations, int) and iterations > 1
