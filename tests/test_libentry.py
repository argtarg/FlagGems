# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import importlib
import importlib.util
import inspect
import multiprocessing
import os
import runpy
import signal
import sqlite3
import sys
import threading
import time
import weakref
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from triton import language as tl

import flag_gems
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.code_cache import config_cache_dir
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    libcache,
    major_version,
    minor_version,
)

libentry_mod = importlib.import_module("flag_gems.utils.libentry")
cost_model_mod = importlib.import_module("flag_gems.flagtune.inference.cost_model")
flagtune_runtime_mod = importlib.import_module("flag_gems.runtime.flagtune")
_REAL_ENSURE_PROPOSER = cost_model_mod.ensure_proposer
HAS_FLAGTREE_FLAGTUNE = importlib.util.find_spec("triton.flagtune") is not None
requires_flagtree_flagtune = pytest.mark.skipif(
    not HAS_FLAGTREE_FLAGTUNE,
    reason="test requires the optional FlagTree FlagTune package",
)


@pytest.fixture(autouse=True)
def isolate_cost_model_state(monkeypatch):
    """Mode resolution must not probe; each test owns independent fuse state."""
    # Each test owns independent AUTO cooldown state.
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_DISABLED_OPS", set())
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_RETRY_AFTER", {})
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_IDENTITIES", {})
    monkeypatch.setattr(cost_model_mod, "_FLAGTUNE_AVAILABILITY", None)

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("mode resolution must not probe a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        unexpected_probe,
    )


def test_libentry_uses_process_local_lock():
    if flag_gems.vendor_name == "ascend":
        assert softmax_kernel_inner.lock is libentry_mod._ASCEND_FIRST_RUN_LOCK
    else:
        assert type(softmax_kernel_inner.lock) is type(threading.Lock())


def test_libentry_replaces_inherited_lock(monkeypatch):
    monkeypatch.setattr(libentry_mod, "_new_entry_lock", threading.Lock)
    entry = libentry()(softmax_kernel_inner.jit_function)
    inherited_lock = entry.lock
    inherited_lock.acquire()
    entry._lock_pid = -1
    entry._cpu_cache["old-process"] = object()
    entry._ensure_process_lock()
    assert entry.lock is not inherited_lock
    assert entry.lock.acquire(blocking=False)
    entry.lock.release()
    inherited_lock.release()
    assert not entry._cpu_cache


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
@pytest.mark.parametrize("vendor", ["nvidia", "ascend"])
def test_libentry_fork_child_first_calls_share_one_lock(monkeypatch, vendor):
    monkeypatch.setattr(libentry_mod.device, "vendor_name", vendor)
    # Exercise the real run/initialization path without touching a device runtime.
    entry = object.__new__(libentry_mod.LibEntry)
    entry.lock = libentry_mod._new_entry_lock()
    entry._lock_pid = os.getpid()
    entry._cache_binding = True
    entry._flagtune_state = object()
    clears = []

    class CountingCache(dict):
        def clear(self):
            clears.append(id(self))
            # Let the other first caller reach the initialization guard.
            time.sleep(0.01)
            super().clear()

    entry.kernel_cache = (CountingCache(old=1),)
    entry._cpu_cache = CountingCache(old=1)
    entry._launch_plans = CountingCache(old=1)
    entry._run_cached = lambda args, kwargs: id(entry.lock)
    inherited_lock = entry.lock
    inherited_lock.acquire()
    ctx = multiprocessing.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)

    def child():
        barrier = threading.Barrier(2)
        results = []

        def first_call():
            barrier.wait(timeout=5)
            results.append(entry.run(grid=(1,)))

        workers = [threading.Thread(target=first_call) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5)
        sender.send(
            (
                results,
                clears,
                entry.lock is not inherited_lock
                and (
                    vendor != "ascend"
                    or entry.lock is libentry_mod._ASCEND_FIRST_RUN_LOCK
                ),
                entry._lock_pid == os.getpid(),
                entry._flagtune_state is None,
                all(
                    not cache
                    for cache in (
                        *entry.kernel_cache,
                        entry._cpu_cache,
                        entry._launch_plans,
                    )
                ),
            )
        )
        sender.close()

    process = ctx.Process(target=child)
    try:
        # The child must also replace an inherited initialization gate.
        with libentry_mod._PROCESS_INIT_LOCK:
            process.start()
        sender.close()
        assert receiver.poll(15), "child initialization did not complete"
        results, clears, fresh_lock, fresh_pid, reset_tune, empty_caches = (
            receiver.recv()
        )
        process.join(timeout=5)
        assert process.exitcode == 0
        assert len(results) == 2 and results[0] == results[1]
        assert len(clears) == 3 and len(set(clears)) == 3
        assert fresh_lock and fresh_pid and reset_tune and empty_caches
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        receiver.close()
        sender.close()
        inherited_lock.release()


# not_raises is copied from https://gist.github.com/oisinmulvihill/45c14271fad7794a4a52516ecb784e69
@contextmanager
def not_raises(ExpectedException):
    try:
        yield

    except ExpectedException as error:
        raise AssertionError(f"Raised exception {error} when it should not!")

    except Exception as error:
        raise AssertionError(f"An unexpected exception {error} raised.")


def test_flagtune_environment_controls_operator_selection(monkeypatch):
    """Apply global and per-operator selection using each operator's capability."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "")
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE", "0")

    assert flagtune_runtime_mod.flagtune_enabled("mm") is False

    monkeypatch.setenv("USE_FLAGTUNE", "1")

    assert flagtune_runtime_mod.flagtune_enabled("mm") is True

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    flagtune_runtime_mod.flagtune(include=["mm"])
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=False)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.COST_MODEL
    )

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


@pytest.mark.parametrize(
    ("supports_cost_model", "use_flagtune", "use_cost_model", "expected"),
    [
        (False, None, None, "default"),
        (False, None, "0", "default"),
        (False, None, "1", "default"),
        (False, "0", None, "default"),
        (False, "0", "0", "default"),
        (False, "0", "1", "default"),
        (False, "1", None, "expanded"),
        (False, "1", "0", "expanded"),
        (False, "1", "1", "expanded"),
        (True, None, None, "cost_model"),
        (True, None, "0", "expanded"),
        (True, None, "1", "cost_model"),
        (True, "0", None, "default"),
        (True, "0", "0", "default"),
        (True, "0", "1", "default"),
        (True, "1", None, "cost_model"),
        (True, "1", "0", "expanded"),
        (True, "1", "1", "cost_model"),
    ],
)
def test_tuning_mode_environment_matrix(
    monkeypatch,
    supports_cost_model,
    use_flagtune,
    use_cost_model,
    expected,
):
    """Cover every switch combination for adapted and unadapted operators."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)

    mode = flagtune_runtime_mod.resolve_tuning_mode(
        "mm", supports_cost_model=supports_cost_model
    )

    assert mode.value == expected


@pytest.mark.parametrize(
    ("use_flagtune", "use_cost_model", "expected"),
    [
        (None, None, "cost_model"),
        (None, "0", "expanded"),
        (None, "1", "cost_model"),
        ("0", None, "default"),
        ("0", "0", "default"),
        ("0", "1", "default"),
        ("1", None, "cost_model"),
        ("1", "0", "expanded"),
        ("1", "1", "cost_model"),
    ],
)
def test_tuning_mode_defers_missing_package_handling_to_policy(
    monkeypatch,
    use_flagtune,
    use_cost_model,
    expected,
):
    """Model availability must not override intent during mode selection."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)

    mode = flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)

    assert mode.value == expected


@pytest.mark.parametrize("source", ["api", "env"])
@pytest.mark.parametrize(
    ("include", "selected"),
    [
        ("router_gemm", {"router_gemm"}),
        ("mv", {"mv", "mv_row", "mv_column", "mv_reduce"}),
        ("mv_column", {"mv_column"}),
    ],
)
def test_flagtune_public_operator_selection(monkeypatch, source, include, selected):
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    if source == "api":
        monkeypatch.setenv("FLAGTUNE_INCLUDE", "")
        flag_gems.flagtune(include=[include])
        assert os.environ["FLAGTUNE_INCLUDE"] == include
    else:
        monkeypatch.setenv("FLAGTUNE_INCLUDE", include)

    # Check the unadapted path as well: this selects the reduce kernel's space
    # and the fallback space when an adapted kernel cannot use its model.
    names = ("router_gemm", "mv", "mv_row", "mv_column", "mv_reduce", "mm")
    assert {
        name for name in names if flagtune_runtime_mod.flagtune_enabled(name)
    } == selected


def test_flagtune_registered_include_group(monkeypatch):
    settings = flagtune_runtime_mod
    monkeypatch.setattr(settings, "_flagtune_op_registry", {})
    monkeypatch.setattr(settings, "_registry_revision", 0)
    monkeypatch.setattr(settings, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "")

    settings.register_flagtune_op("projection")
    settings.register_flagtune_op("projection_bias")
    flag_gems.flagtune(include=["projection"])
    settings.register_flagtune_op("reduce_partials", include_group="projection")
    assert settings.flagtune_enabled("reduce_partials")
    assert not settings.flagtune_enabled("projection_bias")

    flag_gems.flagtune(include=["reduce_partials"])
    assert settings.flagtune_enabled("reduce_partials")
    assert not settings.flagtune_enabled("projection")
    with pytest.raises(ValueError, match="Unknown FlagTune include group"):
        settings.register_flagtune_op("other", include_group="typo")


def test_legacy_fallback_honors_operator_include(monkeypatch):
    """Select Expanded for an explicitly included op after Cost Model fallback."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "mm")

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=False)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


@pytest.mark.parametrize("use_flagtune", [None, "1"])
def test_expanded_request_does_not_probe_platform_package(monkeypatch, use_flagtune):
    """An explicit Expanded route must not require model discovery."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Expanded mode must not resolve a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        fail_if_called,
    )

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


def test_adapted_operator_rejects_invalid_cost_model_setting(monkeypatch):
    """Invalid user intent is rejected before any availability check."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "true")

    with pytest.raises(ValueError, match="USE_FLAGTUNE_COST_MODEL"):
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)


def test_disabled_flagtune_does_not_probe_platform_package(monkeypatch):
    """Keep explicit Default mode free of device, model, and network access."""
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("disabled FlagTune must not resolve a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        fail_if_called,
    )

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.DEFAULT
    )


def test_adapted_tuning_mode_prefers_cost_model_when_both_enabled(monkeypatch):
    """Treat both enabled switches as an explicit Cost Model request."""
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.COST_MODEL
    )


@pytest.mark.parametrize("name", ["USE_FLAGTUNE", "USE_FLAGTUNE_COST_MODEL"])
def test_tuning_mode_rejects_non_binary_environment_values(monkeypatch, name):
    """Fail fast instead of silently treating malformed switches as disabled."""
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv(name, "true")

    with pytest.raises(ValueError, match=f"{name} must be 0 or 1"):
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)


def test_adapted_libtuner_switches_default_expanded_and_cost_model(monkeypatch):
    """Apply all three paths through the same environment-mode resolver."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.DEFAULT
        _flagtune_warned = False
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.EXPANDED
    assert tuner.configs is expanded_configs

    monkeypatch.setenv("USE_FLAGTUNE", "0")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.DEFAULT
    assert tuner.configs is default_configs


def test_libtuner_apply_defers_model_availability_to_policy(monkeypatch):
    """Applying the mode only installs configs; the policy handles missing models."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.COST_MODEL
        _flagtune_warned = False
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs


@pytest.mark.parametrize(
    ("use_flagtune", "use_cost_model", "expected_mode", "use_expanded_configs"),
    [
        (None, None, "default", False),
        (None, "0", "default", False),
        (None, "1", "default", False),
        ("0", "0", "default", False),
        ("1", None, "expanded", True),
        ("1", "0", "expanded", True),
        ("1", "1", "expanded", True),
    ],
)
def test_official_triton_libtuner_uses_unadapted_routes(
    monkeypatch,
    use_flagtune,
    use_cost_model,
    expected_mode,
    use_expanded_configs,
):
    """Ignore Cost Model annotations when the FlagTree runtime is unavailable."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.DEFAULT
        _flagtune_warned = False
        configs = default_configs
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    changed = LibTuner.apply_flagtune(tuner)

    # The first call initializes the selection token even in Default mode.
    assert changed is True
    assert tuner._flagtune_mode.value == expected_mode
    expected_configs = expanded_configs if use_expanded_configs else default_configs
    assert tuner.configs is expected_configs
    assert tuner.strategy == (
        "expanded_strategy" if use_expanded_configs else "default_strategy"
    )
    assert LibTuner.apply_flagtune(tuner) is False


def softmax_inner_decorator_cascade(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype

    out = torch.empty_like(inp, dtype=dtype)

    with torch_device_fn.device(out.device):
        grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
        softmax_kernel_inner[grid](
            out,
            inp,
            M,
            N,
            DUMMY=60,
        )
    return out


def softmax_inner_pass_kernel_arg_via_kw(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype
    out = torch.empty_like(inp, dtype=dtype)

    grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
    softmax_kernel_inner[grid](
        out,
        inp,
        M,
        N=N,
        DUMMY=60,
    )
    return out


def softmax_inner_kernel_arg_apply_default(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype
    out = torch.empty_like(inp, dtype=dtype)

    grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
    softmax_kernel_inner[grid](
        out,
        inp,
        M,
        N,
    )
    return out


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"TILE_N": 32}),
        triton.Config({"TILE_N": 64}),
        triton.Config({"TILE_N": 128}),
        triton.Config({"TILE_N": 256}),
        triton.Config({"TILE_N": 512}),
        triton.Config({"TILE_N": 1024}),
    ],
    key=["N"],
)
@triton.heuristics(
    values={
        "TILE_M": lambda args: 1024 // args["TILE_N"],
        "ONE_TILE_PER_CTA": lambda args: args["TILE_N"] >= args["N"],
    },
)
@triton.jit
def softmax_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    DUMMY=42,
):
    _ = DUMMY
    pid_m = tl.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        input_ptrs = input_ptr + offset
        mask = (m_offsets[:, None] < M) & (n_offsets < N)
        inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
        m = tl.max(inp, 1)
        e = tl.exp(inp - m[:, None])
        z = tl.sum(e, 1)
        out = e / z[:, None]
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_M], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_M], value=0.0, dtype=tl.float32)

        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, tl.max(inp, 1))
            alpha = m - m_new
            z = z * tl.exp(alpha) + tl.sum(tl.exp(inp - m_new[:, None]), axis=1)
            m = m_new
            n_offsets += TILE_N
            offset += TILE_N

        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
            o = tl.exp(inp - m[:, None]) / z[:, None]
            output_ptrs = output_ptr + offset
            tl.store(output_ptrs, o, mask=mask)
            n_offsets += TILE_N
            offset += TILE_N


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_decorator_cascade():
    # to test inner decorator can use arguments supplied by outer decorator
    # and grid function can use arguments supplied by all the decorator
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_decorator_cascade(x, dim=2)


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_pass_kernel_arg_via_kw():
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_pass_kernel_arg_via_kw(x, dim=2)


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_kernel_arg_apply_default():
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_kernel_arg_apply_default(x, dim=2)


class TaskThread(threading.Thread):
    def __init__(self, func, args):
        threading.Thread.__init__(self)
        self.func = func
        self.args = args

    def run(self):
        return self.func(*self.args)


def run_two_threads():
    devices = [0, 0]
    fs = []

    def task_fn(dev):
        x = torch.randn((128, 128, 128), device=dev)
        return softmax_inner_decorator_cascade(x, 1)

    for dev in devices:
        work = TaskThread(task_fn, (dev,))
        work.start()
        fs.append(work)

    for i in range(len(fs)):
        fs[i].join()


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_threadsafety():
    for i in range(100):
        with not_raises(Exception):
            run_two_threads()


DESCRIPTOR_KEY = ("TensorDescriptor", torch.float16, (2, 3), (3, 1), (1, 3), "zero")


class ResolvedDescriptor:
    """Stands in for the descriptor class resolved from the active Triton."""

    __hash__ = None
    shape = (2, 3)
    strides = (3, 1)
    block_shape = (1, 3)
    padding = "zero"

    def __init__(self, dtype=torch.float16):
        self.base = SimpleNamespace(dtype=dtype)


@pytest.fixture
def descriptor_module(monkeypatch):
    module = SimpleNamespace(TensorDescriptor=ResolvedDescriptor)
    monkeypatch.setitem(sys.modules, "triton.tools.tensor_descriptor", module)
    monkeypatch.setattr(libentry_mod, "_TENSOR_DESCRIPTOR_TYPE", None)
    return module


def test_descriptor_cache_key_uses_resolved_type(descriptor_module):
    """Resolved Triton descriptor types use the structural cache key."""

    class TensorDescriptor:
        shape = (9,)

    resolved = ResolvedDescriptor()
    same_name = TensorDescriptor()

    assert libentry_mod._descriptor_cache_key(resolved) == DESCRIPTOR_KEY
    assert libentry_mod._descriptor_cache_key(same_name) is same_name


def test_descriptor_cache_key_without_descriptor_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.tools.tensor_descriptor", None)
    monkeypatch.setattr(libentry_mod, "_TENSOR_DESCRIPTOR_TYPE", None)
    value = object()
    assert libentry_mod._descriptor_cache_key(value) is value


@pytest.mark.parametrize("has_error_class", [False, True])
def test_model_bundle_missing_error_supports_older_flagtree(
    monkeypatch, has_error_class
):
    class MissingBundleError(Exception):
        pass

    loader = SimpleNamespace()
    if has_error_class:
        loader.ModelBundleMissingError = MissingBundleError
    monkeypatch.setitem(sys.modules, "triton.flagtune.runtime.model_loader", loader)
    expected = (
        MissingBundleError
        if has_error_class
        else cost_model_mod.NoModelBundleMissingError
    )
    assert cost_model_mod.model_bundle_missing_error() is expected


def test_libentry_key_without_vendor_hook(monkeypatch):
    """Tensor-like arguments key on dtype and pointer alignment."""
    monkeypatch.setattr(libentry_mod, "device", SimpleNamespace(vendor_name="nvidia"))
    entry = SimpleNamespace(
        divisibility=16, _tensor_spec_fn=libentry_mod.LibEntry._resolve_tensor_spec_fn()
    )

    aligned = SimpleNamespace(dtype="f32", data_ptr=lambda: 32)
    misaligned = SimpleNamespace(dtype="f32", data_ptr=lambda: 33)

    assert libentry_mod.LibEntry.key(entry, (aligned, misaligned, 7), (), ()) == (
        ("f32", True),
        ("f32", False),
        (int, 7),
    )


@pytest.mark.parametrize("backend_state", ["missing", "no_hook", "with_hook"])
def test_libentry_key_with_hygon_backend(monkeypatch, backend_state):
    """Resolve optional Hygon tensor specialization when creating the entry."""
    backend = SimpleNamespace()
    if backend_state == "with_hook":
        backend.get_tensor_specialization = lambda arg: "hcu"
    monkeypatch.setattr(libentry_mod, "device", SimpleNamespace(vendor_name="hygon"))
    monkeypatch.setattr(triton.backends, "hcu", SimpleNamespace(), raising=False)
    monkeypatch.setitem(
        sys.modules,
        "triton.backends.hcu.compiler",
        None if backend_state == "missing" else SimpleNamespace(HIPBackend=backend),
    )
    entry = SimpleNamespace(
        divisibility=16, _tensor_spec_fn=libentry_mod.LibEntry._resolve_tensor_spec_fn()
    )
    tensor = SimpleNamespace(dtype="f32", data_ptr=lambda: 32)
    tensor_key = ("f32", True, "hcu") if backend_state == "with_hook" else ("f32", True)

    assert libentry_mod.LibEntry.key(entry, (tensor, 7), (), ()) == (
        tensor_key,
        (int, 7),
    )


def test_libentry_key_normalizes_descriptor_arguments(descriptor_module):
    """Normalize descriptors before composing the public LibEntry key."""
    descriptor = ResolvedDescriptor()
    entry = SimpleNamespace(divisibility=16)

    key = libentry_mod.LibEntry.key(
        entry,
        (descriptor,),
        (descriptor, 7),
        (descriptor,),
    )
    assert key == ((tuple, DESCRIPTOR_KEY), tuple, "i32", DESCRIPTOR_KEY)
    hash(key)


@pytest.mark.parametrize("keyword_first", [False, True])
@pytest.mark.parametrize("cache_binding", [False, True])
@pytest.mark.parametrize("has_flagtune_tuner", [False, True])
def test_libentry_run_normalizes_keyword_descriptors(
    monkeypatch, descriptor_module, keyword_first, cache_binding, has_flagtune_tuner
):
    """Both calling styles share a cache key and pass real descriptors on launch."""

    @triton.jit
    def kernel(a_desc):
        pass

    entry = libentry_mod.LibEntry(kernel, cache_binding=cache_binding)
    entry._has_flagtune_tuner = has_flagtune_tuner
    monkeypatch.setattr(entry, "_apply_flagtune", lambda device=None, *args: None)
    monkeypatch.setattr(libentry_mod.torch_device_fn, "current_device", lambda: "cpu")
    launches = []
    compiled_calls = []

    class FakeCompiledKernel:
        def __getitem__(self, grid):
            return lambda *args: launches.append((grid, args))

    compiled = FakeCompiledKernel()

    def fake_run(*args, **kwargs):
        compiled_calls.append((args, kwargs))
        return compiled

    monkeypatch.setattr(kernel, "run", fake_run)
    descriptor = ResolvedDescriptor()
    descriptor.base = torch.empty(1, dtype=torch.bfloat16, device="cpu")
    for keyword in (keyword_first, not keyword_first):
        if keyword:
            entry.run(a_desc=descriptor, grid=(1,))
        else:
            entry.run(descriptor, grid=(1,))
    assert len(compiled_calls) == 1
    assert launches == [((1, 1, 1), (descriptor,))]
    assert len(entry._cpu_cache) == 1
    if has_flagtune_tuner:
        assert next(iter(entry._cpu_cache))[-1] == (
            "flagtune_dtypes",
            "torch.bfloat16",
        )

    # Equal descriptor layouts with different input dtypes must not reuse the
    # compiled kernel, including when the descriptor is passed by keyword.
    descriptor_fp16 = ResolvedDescriptor()
    descriptor_fp16.base = torch.empty(1, dtype=torch.float16, device="cpu")
    entry.run(a_desc=descriptor_fp16, grid=(1,))
    assert len(compiled_calls) == 2
    assert len(entry._cpu_cache) == 2


def test_libentry_key_orders_specialization_then_dns_then_constexpr():
    """Pin the specialization, non-specialization and constexpr key order."""
    entry = SimpleNamespace(divisibility=16)

    assert libentry_mod.LibEntry.key(entry, ("a",), (7,), ("const", 3)) == (
        (str, "a"),
        "i32",
        "const",
        3,
    )


def test_libentry_key_buckets_integers_by_triton_width():
    """Reproduce Triton's integer bucketing for do-not-specialize arguments."""
    entry = SimpleNamespace(divisibility=16)
    tensor = SimpleNamespace(dtype="f16", data_ptr=lambda: 0)
    assert libentry_mod.LibEntry.key(
        entry, (), (0, 2**31 - 1, 2**31, 2**63, tensor, "text"), ()
    ) == (
        "i32",
        "i32",
        "i64",
        "u64",
        "f16",
        str,
    )


def test_libentry_launch_options_key_selects_compile_options():
    """Only non-parameter keywords are keyed, independent of their order."""
    entry = SimpleNamespace(_kernel_params=frozenset({"x", "BLOCK"}))
    launch = dict(grid=(4,), warmup=False, BLOCK=64, num_warps=4, num_stages=2)

    key = libentry_mod.LibEntry._launch_options_key(entry, launch)

    assert key == (("num_stages", "2"), ("num_warps", "4"))
    assert key == libentry_mod.LibEntry._launch_options_key(
        entry, dict(reversed(launch.items()))
    )
    assert libentry_mod.LibEntry._launch_options_key(entry, {"grid": (4,)}) == ()
    hash(libentry_mod.LibEntry._launch_options_key(entry, {"cluster_dims": [1, 1, 1]}))


@pytest.mark.parametrize("cache_binding", [False, True])
def test_libentry_run_separates_compile_options(monkeypatch, cache_binding):
    """A launch must run a kernel compiled with the options it asked for."""

    @triton.jit
    def kernel(n, BLOCK: tl.constexpr):
        pass

    entry = libentry_mod.LibEntry(kernel, cache_binding=cache_binding)
    monkeypatch.setattr(libentry_mod.torch_device_fn, "current_device", lambda: "cpu")
    compiled_with = []
    launched_with = []

    class FakeCompiledKernel:
        def __init__(self, num_stages):
            self.num_stages = num_stages

        def __getitem__(self, grid):
            return lambda *args: launched_with.append(self.num_stages)

    def fake_compile(*args, **kwargs):
        compiled_with.append(kwargs.get("num_stages"))
        return FakeCompiledKernel(kwargs.get("num_stages"))

    monkeypatch.setattr(kernel, "run", fake_compile)
    cached_launches = []
    run_cached = entry._run_cached

    def spy_run_cached(args, kwargs):
        result = run_cached(args, kwargs)
        cached_launches.append(result is not None)
        return result

    monkeypatch.setattr(entry, "_run_cached", spy_run_cached)
    for num_stages in (2, 5, 2, 5):
        entry.run(8, BLOCK=64, grid=(1,), num_stages=num_stages)

    # The first launch of each option compiles through `kernel.run`; the repeats
    # must hit the entry built with the same option, on either binding path.
    assert compiled_with == [2, 5]
    assert launched_with == [2, 5]
    assert len(entry._cpu_cache) == 2
    # The cached binder keys entries exactly as the generic path stores them, or
    # it would miss every launch that carries an option and never engage. Whether
    # it engages is `entry._cache_binding`, not the `cache_binding` that was
    # asked for: the binder only exists on the Triton versions whose launch
    # convention it follows, and `_run_cached` is never called on the others.
    expected = [False, False, True, True] if entry._cache_binding else []
    assert cached_launches == expected


def test_hash_generation():
    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_a(x, y):
        return x + y + 1

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_b(x, y):
        return x + y

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_a_copy(x, y):
        return x + y + 1

    assert kernel_a.kernel_hash != kernel_a_copy.kernel_hash
    assert kernel_a.kernel_hash != kernel_b.kernel_hash


def test_hash_changes_when_dependency_modified():
    @triton.jit
    def sub_func(x, y):
        return x + y

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    original_hash = main_kernel.kernel_hash

    @triton.jit
    def sub_func(x, y):  # noqa:F811
        return x + y + 1

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    modified_hash = main_kernel.kernel_hash

    assert original_hash != modified_hash, (
        f"Expected different hashes when sub-function changes, "
        f"but got same hash: {original_hash}"
    )
    original_hash = modified_hash

    @triton.jit
    def sub_func(x, y, z=0):  # noqa:F811
        return x + y + z

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    modified_hash = main_kernel.kernel_hash
    assert original_hash != modified_hash, (
        f"Expected different hashes when sub-function changes, "
        f"but got same hash: {original_hash}"
    )


_VLLM_LIBCACHE_WORKER = "_vllm_libcache_worker"
_VLLM_LIBCACHE_READY_KEY = "_cache_ready"


def _write_vllm_libcache_configs(cache_ready):
    cache = libcache["test_vllm_operator"]
    cache[(128, 256, "torch.float32")] = triton.Config({"TILE_SIZE": 64}, num_warps=4)
    cache[(256, 512, "torch.float32")] = triton.Config({"TILE_SIZE": 128}, num_warps=8)
    cache_ready.set()
    while True:
        time.sleep(0.1)


if __name__ == _VLLM_LIBCACHE_WORKER:
    # runpy inserts the Event into this worker's execution namespace.
    worker_ready = globals()[_VLLM_LIBCACHE_READY_KEY]
    _write_vllm_libcache_configs(worker_ready)


@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="Issue #2826: Cannot re-initialize MUSA in forked subprocess",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "metax",
    reason="Issue #2827: It's not stable in full test though it's passed by single test",
)
def test_libcache_vllm_signal_scenario():
    cache_file_name = (
        f"TunedConfig_{torch.cuda.get_device_name().replace(' ', '_')}_triton_{major_version}_{minor_version}.db"
        if device.vendor_name == "nvidia"
        else f"TunedConfig_{device.vendor_name}_triton_{major_version}_{minor_version}.db"
    )
    cache_path = config_cache_dir() / cache_file_name
    ctx = multiprocessing.get_context()
    cache_ready = ctx.Event()
    # Load this module after the child starts so import-time locks can be cleaned up.
    process = ctx.Process(
        target=runpy.run_path,
        args=(__file__,),
        kwargs={
            "run_name": _VLLM_LIBCACHE_WORKER,
            "init_globals": {_VLLM_LIBCACHE_READY_KEY: cache_ready},
        },
    )
    process.start()
    try:
        assert cache_ready.wait(timeout=30), (
            "child process did not finish writing LibCache entries before timeout "
            f"(exitcode={process.exitcode})"
        )
        os.kill(process.pid, signal.SIGINT)
        process.join(timeout=5)

        cache_saved = False
        if cache_path.exists():
            cache = libcache["test_vllm_operator"]
            if (128, 256, "torch.float32") in cache and (
                256,
                512,
                "torch.float32",
            ) in cache:
                cache_saved = True

        if flag_gems.vendor_name != "cambricon":
            # TODO: (cambricon) Sqlite DO NOT approve that data can be written into
            # db file correctly, expecially in multiprocessing circumstances.
            assert (
                cache_saved
            ), f"Test documented current behavior: cache_saved={cache_saved}"
    finally:
        if process.is_alive():
            os.kill(process.pid, signal.SIGKILL)
            process.join()


@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads"
    or True,  # TODO: skip currently due to libcache table rename
    reason="Issue #2826: Cannot re-initialize MUSA in forked subprocess",
)
def test_libcache_concurrent_write_on_signal():
    """
    Tests that LibCache can handle concurrent writes from multiple processes
    when they are all terminated by a signal. This simulates a scenario where
    multiple vLLM workers are terminated at once.
    """
    NUM_PROCESSES = 10
    TABLE_NAME = "test_concurrent_signal_operator"

    def child_process_main(process_id):
        cache = libcache[TABLE_NAME]
        cache[(f"key_from_proc_{process_id}",)] = triton.Config(
            {}, num_warps=process_id + 1
        )
        while True:
            time.sleep(0.1)

    cache_file_name = (
        f"TunedConfig_{torch.cuda.get_device_name().replace(' ', '_')}_triton_{major_version}_{minor_version}.db"
        if device.vendor_name == "nvidia"
        else f"TunedConfig_{device.vendor_name}_triton_{major_version}_{minor_version}.db"
    )
    cache_path = config_cache_dir() / cache_file_name
    if cache_path.exists():
        try:
            with sqlite3.connect(cache_path, timeout=10.0) as conn:
                conn.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        except sqlite3.Error:
            pass

    ctx = multiprocessing.get_context("fork")
    processes = [
        ctx.Process(target=child_process_main, args=(i,)) for i in range(NUM_PROCESSES)
    ]
    for p in processes:
        p.start()

    try:
        time.sleep(2)
        for p in processes:
            os.kill(p.pid, signal.SIGTERM)

        for p in processes:
            p.join(timeout=10)

        total_entries = 0
        if cache_path.exists():
            with sqlite3.connect(cache_path) as conn:
                try:
                    cursor = conn.cursor()
                    cursor.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                    total_entries = cursor.fetchone()[0]
                except sqlite3.OperationalError:
                    pass  # Table might not exist if saving failed

        assert total_entries == NUM_PROCESSES, (
            f"Expected {NUM_PROCESSES} entries from concurrent processes, "
            f"but found {total_entries}."
        )

    finally:
        for p in processes:
            if p.is_alive():
                p.kill()
        if cache_path.exists():
            try:
                cache_path.unlink()
            except sqlite3.Error:
                pass


@pytest.mark.parametrize("phase", ["launch", "pre_hook", "policy"])
def test_tuner_releases_input_after_failure(monkeypatch, phase):
    """Failed compile/tuning/launch calls cannot retain caller-owned storage."""

    def fail(*args, **kwargs):
        raise RuntimeError("injected tuner failure")

    config = triton.Config(
        {"BLOCK": 16}, pre_hook=fail if phase == "pre_hook" else None
    )

    class FakeFn:
        @staticmethod
        def run(*args, **kwargs):
            return fail()

    class FakeTuner:
        arg_names = ["x"]
        configs = [config]
        fn = FakeFn()
        best_config = None

    if phase == "policy":
        monkeypatch.setattr(
            libentry_mod, "_supports_flagtune_cost_model", lambda _: True
        )
        monkeypatch.setattr(cost_model_mod, "_COST_MODEL_DISABLED_OPS", {"failure"})
        monkeypatch.setattr(cost_model_mod, "failure_key", fail)
    tuner = FakeTuner()
    tensor = torch.ones(16)
    reference = weakref.ref(tensor)
    with pytest.raises(RuntimeError, match="injected tuner failure"):
        LibTuner.run(tuner, tensor)
    assert tuner.nargs is None
    del tensor
    gc.collect()
    assert reference() is None
