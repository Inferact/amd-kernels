# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""FP8 paged index scorer fused with the per-row top-2048 of the GLM-5.4 DSA decode indexer (gfx950, FlyDSL).

``reference.py`` is the contract; ``host.py`` the entry and its launch configuration; ``lists.py`` the chunk role
(scores and per-chunk top lists, the logits never reach memory); ``merge.py`` the row-merge role; ``fused.py`` the
one kernel that runs both.
"""

from .host import fp8_paged_score_topk, prefer_fused, supports_cache
from .reference import TOPK

__all__ = ["TOPK", "fp8_paged_score_topk", "prefer_fused", "supports_cache"]
