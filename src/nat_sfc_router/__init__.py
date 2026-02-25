# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
NAT SFC Router - LLM Router v2 (Experimental)

A next-generation routing system that automates tradeoffs between accuracy,
speed, and cost by analyzing user prompts and identifying optimal models.

Supports two routing strategies:
- Intent-based classification (using Qwen 1.7B)
- Auto-routing (using CLIP embeddings + trained neural network)
"""

__version__ = "0.1.0"

from nat_sfc_router.functions.router_fn import sfc_router
from nat_sfc_router.functions.healthcheck_fn import healthcheck_fn
from nat_sfc_router.functions.hf_intent_objective_fn import hf_intent_objective_fn
from nat_sfc_router.functions.nn_objective_fn import nn_objective_fn

__all__ = [
    "sfc_router",
    "healthcheck_fn",
    "hf_intent_objective_fn",
    "nn_objective_fn",
]
