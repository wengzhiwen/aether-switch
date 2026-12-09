# GPU allocations and instances

A mode describes a prepared application recipe. A version 2 instance binds that recipe to one declared, ordered set of GPU UUIDs. Several instances may run on the same host when their GPU sets and listeners do not conflict. Each instance owns its GPUs even while its API is idle and no model is resident.

## Stable GPU names

Keep the permitted UUIDs in `[gpu].uuids` in the ignored operator `machine.toml`. Add names under `[gpu.aliases]`:

```toml
[gpu]
uuids = ["GPU-REPLACE-FIRST", "GPU-REPLACE-SECOND", "GPU-REPLACE-THIRD"]
released_memory_max_mib = 256
release_timeout_seconds = 45

[gpu.aliases]
pro4000-1 = "GPU-REPLACE-FIRST"
pro4000-2 = "GPU-REPLACE-SECOND"
pro5000 = "GPU-REPLACE-THIRD"
```

These are placeholders. Discover each actual UUID with `nvidia-smi`; the aliases belong to the operator. Do not use changing `nvidia-smi` indices as persistent identities. The GPU order within an allocation defines the application's logical CUDA order; the order in a user's selection does not reverse a prepared pipeline.

## Declare supported allocations

A version 2 adapter uses `[control] version = 2` and declares `[allocations.<name>]`, each with an ordered `gpus` list. Optional allocation `settings` carry recipe-specific values such as a distinct listener port. See the [mode template](../templates/mode/mode.toml) and the [vLLM PP2 example](../examples/modes/vllm-qwen36-35b-pp2/README.md).

Selection must match a declared allocation. A two-GPU PP recipe does not become a single-GPU recipe by supplying one UUID. Memory capacity, quantization, PP/TP and component placement still belong to the adapter and require separate preparation and inference validation. Two allocations using the same GPU set need an explicit allocation name to disambiguate them.

## Select GPUs

After preparing and registering an installed version 2 mode:

```bash
./mgr gpus
./mgr list --gpus gpu-1,gpu-2
./mgr plan vllm --gpus gpu-1,gpu-2
./mgr check vllm --gpus gpu-1,gpu-2
./mgr switch vllm --gpus gpu-1,gpu-2
./mgr status --json
```

`plan` performs target preflight without stopping or launching anything. It reports the target binding, instances it would displace, the full affected GPU set and a state fingerprint. A plan describes the observed state; execution must recheck ownership, resources and listeners before changing it.

An explicit `--allocation` selects a named prepared recipe. `--instance` names a binding when needed. Instances of the same mode need their own writable runtime, ports, locks and application state; a different instance name alone cannot make a fixed application port reusable.

## A combination stops as a whole

Suppose a media instance owns `pro5000`, and a Strata instance owns `pro4000-1` plus `pro4000-2`. Selecting a prepared single-card recipe on `pro4000-1` stops the whole Strata instance, leaves `pro4000-2` free and keeps the media instance running. Selecting both PRO 4000 cards can displace two independent instances before starting a two-card recipe.

The controller checks the new target before stopping any displaced instance. Locks cover the target GPUs **and all GPUs of every displaced combination**. Operations touching those resources compete; operations on disjoint sets may proceed independently. Listener checks remain host-wide. Only a displaced instance's positively identified listeners may be reused; a retained instance's ports are conflicts.

Release checks apply to GPUs being handed off, rather than requiring unrelated GPUs to become idle. A failed startup cleans only the attempted instance and keeps its logs. Displaced work is not replayed, and the old recipe is not automatically reloaded. Unknown processes are reported and never killed.

## Status and stopping

Status reports per-instance identity, GPU ownership, loading/ready/busy state and operation progress. `healthy`, `accepting_requests` and `busy` remain independent adapter fields. No status query submits inference.

When several instances exist, supply the instance or GPU selection to stop the intended owner. Selecting part of a multi-GPU instance stops the entire instance. A targetless stop is accepted for an unambiguous single running instance; use explicit `--all` for a host-wide stop. A healthy selection of the same binding is a no-op even when it is busy; `restart` explicitly interrupts and reloads it.

GPU ownership separates lifecycle and placement. CPU, RAM, page cache, storage and PCIe bandwidth remain shared. Validate concurrent workloads and available host memory before claiming unchanged latency or throughput.

## Legacy deployment migration

Version 1 adapters retain their existing unit names, runtime paths, hook signatures and exclusive ownership of the entire configured GPU pool. A legacy mode can use only two cards internally while still reserving all three in the controller. This conservative behavior protects deployments whose application GPU mapping is not declared to the shared controller.

To migrate an operator mode:

1. Preserve its configuration, environment, inputs, outputs and logs.
2. Declare the exact supported allocations and their ordered UUIDs or aliases.
3. Update all hooks to use the version 2 context, including its instance runtime and settings. Keep application credentials mode-owned.
4. Check that the resolved launch, model topology, listeners, cache paths and probe refer to that instance.
5. Complete preflight and arrange the initial transition from the old whole-pool unit. A currently running three-card legacy combination must stop as one unit.
6. Validate API readiness, model loading, inference and concurrent switching separately. Keep raw evidence in ignored operator storage.

The public examples are disabled. The CPU fixtures establish controller behavior; they do not certify that Wan fits one particular card or that a given 27B model fits a 24 GB device.
