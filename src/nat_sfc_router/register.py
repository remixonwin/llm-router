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
NAT SFC Router Package Registration

This module provides the entry point for registering the router components
with the NAT framework. The actual function imports are handled by the
individual function modules when loaded.
"""

from fastapi import FastAPI, Request
import yaml
import time
import importlib

# Import objective function modules at module scope so that our manual
# endpoint can reference them when initializing the router.  The same
# imports are also performed inside the startup handler purely for logging.
from nat_sfc_router.functions import hf_intent_objective_fn, nn_objective_fn
import os

# Import schema for request parsing
from nat_sfc_router.schema.openai_chat_request import OpenAIChatRequest


# Create a basic FastAPI app with health check endpoint
# This is used when NAT framework is not available
app = FastAPI(title="NAT SFC Router")

# Log routes on startup to aid debugging
@app.on_event("startup")
async def log_routes():
    print("[register] startup: listing routes")
    # Force import and registration of the endpoint
    from nat_sfc_router.functions import healthcheck_fn, router_fn, hf_intent_objective_fn, nn_objective_fn
    print("[register] functions imported")
    for route in app.routes:
        print(f"[register] route: {route.path} -> {route.name}")
    print("[register] startup complete")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Manual endpoint implementation when NAT framework is unavailable
# The original router is normally registered via the NAT framework using
# `nat serve` and the configuration file. In our lightweight demo container
# the NAT package isn't installed, so the `@register_function` decorators
# are no-ops and no HTTP routes are created. To make the demo work we expose
# a minimal FastAPI endpoint here that reads the YAML config, instantiates the
# selected objective function and returns a compatible OpenAI-style response.
# ---------------------------------------------------------------------------

# Cached router callable and metadata
_router_callable = None
_router_name = None

async def _init_router_callable():
    """Load configuration and create the objective function callable once."""
    global _router_callable, _router_name
    if _router_callable is not None:
        return

    # Read config file (location either via env or default path)
    cfg_path = os.getenv("CONFIG_FILE", "config.yml")
    
    # Validate config file path to prevent path traversal attacks
    # Resolve the path and ensure it stays within allowed directories
    try:
        # Get the current working directory as base (where the app runs)
        base_dir = os.getcwd()
        # Use realpath to resolve symlinks and prevent path traversal bypass
        cfg_path_abs = os.path.realpath(os.path.join(base_dir, cfg_path))
        
        # Check if path contains suspicious patterns
        if ".." in cfg_path:
            print(f"[register] warning: suspicious config path '{cfg_path}', using default")
            cfg_path = "config.yml"
            cfg_path_abs = os.path.abspath(os.path.join(base_dir, cfg_path))
        
        # Ensure path stays within the app directory (not system directories)
        suspicious_dirs = ["/etc", "/root", "/sys", "/proc", "/boot", "/dev"]
        for sus_dir in suspicious_dirs:
            if cfg_path_abs.startswith(sus_dir):
                print(f"[register] warning: config path '{cfg_path}' in restricted directory, using default")
                cfg_path = "config.yml"
                cfg_path_abs = os.path.abspath(os.path.join(base_dir, cfg_path))
                break
        
        # Verify the resolved path is within base directory (prevent traversal)
        # Use realpath for both to handle symlinks properly
        base_dir_real = os.path.realpath(base_dir)
        if not cfg_path_abs.startswith(base_dir_real + os.sep) and cfg_path_abs != base_dir_real:
            print(f"[register] warning: config path '{cfg_path}' outside app directory, using default")
            cfg_path = "config.yml"
            cfg_path_abs = os.path.realpath(os.path.join(base_dir, cfg_path))
        
        cfg_path = cfg_path_abs
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    except FileNotFoundError:
        cfg = {}
        print(f"[register] warning: config file not found: {cfg_path}, using defaults")
    except Exception as e:
        # If config can't be read just fall back to nn objective
        cfg = {}
        print(f"[register] warning: failed to read config.yml: {e}")

    # Determine which objective function to use (workflow section takes precedence)
    workflow = cfg.get("workflow", {})
    obj_name = workflow.get("objective_fn") or cfg.get("sfc_router_fn", {}).get("objective_fn")
    if not obj_name:
        obj_name = "nn_objective_fn"  # default if nothing specified

    _router_name = obj_name

    # Dynamically import the module corresponding to the objective function name
    # this ensures we get the module object (not just the function) so that we can
    # access its config class and Builder helper.
    try:
        obj_module = importlib.import_module(f"nat_sfc_router.functions.{obj_name}")
    except ImportError as ie:
        # fallback to neural network logic if import fails
        print(f"[register] warning: failed to import {obj_name} module: {ie}")
        obj_module = importlib.import_module("nat_sfc_router.functions.nn_objective_fn")
        obj_name = "nn_objective_fn"
    # determine config dict from yaml functions section
    cfg_dict = cfg.get("functions", {}).get(obj_name, {}) or {}
    # find appropriate config class name
    if obj_name == "hf_intent_objective_fn":
        config_cls = obj_module.HFIntentObjectiveConfig
    else:
        config_cls = obj_module.NNObjectiveConfig
    config_obj = config_cls(**cfg_dict)

    # Generate the callable by running the async generator
    builder = obj_module.Builder()
    response_fn = None
    async for fn in getattr(obj_module, obj_name)(config_obj, builder):
        response_fn = fn
        break
    _router_callable = response_fn


@app.post("/sfc_router/chat/completions")
async def sfc_router_endpoint(request: Request):
    """Router endpoint that uses the configured objective function to route requests.
    
    This endpoint reads the request, passes it through the configured routing objective
    function (either nn_objective_fn or hf_intent_objective_fn), and returns the selected
    model along with a response in OpenAI-compatible format.
    """
    # Initialize router callable if not already done
    await _init_router_callable()
    
    try:
        # Parse request body
        body = await request.json()
        messages = body.get("messages", [])
        
        # Call the router to get the model recommendation
        if _router_callable is not None:
            # Create a simple request object for the router
            chat_request = OpenAIChatRequest(messages=messages, stream=False)
            
            # Call the router objective function
            result = await _router_callable.acall_invoke(chat_request)
            
            # Handle both tuple return (model, probabilities) and single model return
            if isinstance(result, tuple):
                model_name, probabilities = result
            else:
                model_name = result
        else:
            # Fallback if router not initialized
            model_name = "nvidia/nvidia-nemotron-nano-9b-v2"
            probabilities = {}
            print("[register] warning: router not initialized, using fallback model")
        
        return {
            "id": "chatcmpl-" + str(int(time.time())),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": model_name},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
    except Exception as e:
        print(f"[register] error in sfc_router_endpoint: {e}")
        # Return error in OpenAI-compatible format
        return {
            "id": "chatcmpl-" + str(int(time.time())),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "error",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Router error: An internal error occurred while processing your request."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

