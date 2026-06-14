# ENABLE Library

> **Dynamic Connection Tensor Library** — Cognitive Engine of the APSE 1.1 Ecosystem

[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red.svg)](LICENSE)
[![Status: Pre-Alpha](https://img.shields.io/badge/Status-Pre--Alpha-orange.svg)]()
[![Ecosystem: APSE 1.1](https://img.shields.io/badge/Ecosystem-APSE%201.1-blue.svg)]()
[![Lang: Rust](https://img.shields.io/badge/Language-Rust-orange.svg)]()
[![AXON: axon--lang](https://img.shields.io/badge/Depends-axon--lang-blue.svg)](https://github.com/phoenixc13/axon-lang)

---

## Overview

ENABLE is the **cognitive processing core** of the APSE 1.1 ecosystem. It replaces deep learning infrastructure like PyTorch and TensorFlow with a radically different approach: **maximum cognitive refinement with a minimum number of parameters**.

While conventional neural networks brute-force intelligence through trillions of floating-point parameters, ENABLE operates on **Dynamic Connection Tensors (DCTs)** — graph-native data structures that expand their dimensionality in real time as new hypotheses are formed, and prune dead connections surgically via **localized backpropagation** the moment a sandbox validation fails.

ENABLE does not predict the next token. It **synthesizes causal chains**.

---

## Position in the APSE 1.1 Ecosystem

```
+------------------------------------------------------------------+
| APSE 1.1 ECOSYSTEM |
| |
| [AXON] -----> [ENABLE] <-----> [APEX] |
| Graph Language Cognitive Engine IPC Middleware |
| Zero-Copy Types Dynamic Tensors Semantic Router |
| Node/Edge/Concept Local Backprop Async Orchestrator |
| | |
| +--------[MDC Engine]--------+ |
| | Massive Disruptive Connection | |
| | Graph Builder + Diverger | |
| | Sandbox Validator | |
| | Feedback Loop via ENABLE | |
| +-----------------------------+ |
| |
+------------------------------------------------------------------+
 |
 [Hardware: Bismuth Chips / FPGAs / Seebeck Thermoelectrics]
```

### How ENABLE connects to AXON

- AXON defines `node`, `edge`, and `concept` types as **zero-copy primitives in shared memory**
- ENABLE reads those types directly from shared memory via the `bridge::axon` module
- ENABLE exposes them as **Dynamic Connection Tensors** that the MDC engine operates on
- After a sandbox validation failure, ENABLE's local backprop **surgically prunes only the failed graph connections**, leaving the rest of the network static and energy-free

---

## Core Concepts

### 1. Dynamic Connection Tensor (DCT)

A DCT is **not a static matrix**. It is a graph-backed tensor that:
- **Expands dimensions at runtime** when the MDC diverges new hypothesis branches
- **Collapses dimensions** when branches are pruned by sandbox validation failure
- **Tracks which connections are active** via a per-element boolean mask

```rust
// Rust API example
let mut dct = DynamicConnectionTensor::new(
    shape: [128, 128],   // initial dimensions
    dtype: DType::F32,
    device: Device::SharedMemory,
);

// Diverge: expand tensor to accommodate new hypothesis
dct.expand_dim(Axis::Hypotheses, new_capacity: 64);

// After sandbox failure: prune the failed branch
dct.prune_branch(branch_id: 3, reason: PruneReason::SandboxError);
```

### 2. Local Backpropagation

Conventional backprop recalculates **all parameters** every training step. ENABLE's local backprop is fundamentally different:

```
Conventional: error -> recalculate ALL weights (O(n_params))
ENABLE:       error -> trace to failed node -> recalculate ONLY that subgraph (O(subgraph_size))
```

The gradient mask in each DCT marks exactly **which nodes contributed to the failure**. Only those weights are updated. The rest of the network stays frozen — saving energy, preserving knowledge, and keeping latency deterministic.

### 3. Sandbox Error as Synthetic Training Data

When the AXON sandbox validates a hypothesis and fails, the error is **not discarded**. It is:
1. Captured as a `SandboxError { branch, message, error_code }`
2. Passed to ENABLE via the feedback loop
3. Converted into a **high-precision synthetic training signal**
4. Used to trigger local backprop on the failed subgraph only
5. The pruned connections are marked inactive in the DCT

This means **the system learns from physical simulation failures in real time**, without any human-labeled dataset.

### 4. Cognitive Graph (CogGraph)

The `CogGraph` is the global knowledge structure managed by ENABLE. It contains:
- All active AXON `node` instances as vertices
- All active AXON `edge` instances as graph edges with learned weights
- `concept` instances as higher-order hyperedges encoding causal relationships
- A **pruning mask** tracking which connections are currently active

```
CogGraph state after 3 MDC iterations:

Physics --[0.91]--> MaterialScience --[0.87]--> BiTeHeatsink
   |                     |
 [0.72]              [PRUNED] <-- sandbox rejected this path
   |                     
 FluidDynamics --[0.68]--> ThermalExpansion
```

---

## Repository Structure

```
enable-lib/
|-- src/
| |-- lib.rs          # Library entry point + EnableEngine struct
| |-- tensor/
| | |-- mod.rs        # Dynamic Connection Tensor (DCT)
| | |-- dtype.rs      # Data types: F32, F64, I32, Bool
| | |-- ops.rs        # Tensor operations (matmul, add, activation)
| | `-- mask.rs       # Active/inactive connection mask
| |-- graph/
| | |-- mod.rs        # CogGraph -- global cognitive graph
| | |-- node.rs       # Graph node (wraps AXON Node via bridge)
| | |-- edge.rs       # Graph edge with learned weight
| | `-- concept.rs    # Hyperedge (concept) in the CogGraph
| |-- backprop/
| | |-- mod.rs        # Local backpropagation engine
| | |-- gradient.rs   # Gradient computation (localized)
| | |-- optimizer.rs  # Weight update (SGD, Adam -- minimal params)
| | `-- pruner.rs     # Dead connection pruner
| |-- feedback/
| | |-- mod.rs        # Sandbox error -> synthetic training signal
| | `-- signal.rs     # SyntheticSignal type from SandboxError
| `-- bridge/
|   |-- mod.rs        # Bridge module registry
|   |-- axon.rs       # AXON zero-copy type -> DCT mapping
|   `-- apex.rs       # ENABLE state -> APEX telemetry channel
|
|-- examples/
| |-- basic_dct.rs    # Create and manipulate a DCT
| |-- mdc_iteration.rs # Full MDC iteration: diverge -> sandbox -> prune
| `-- seebeck_learn.rs # Learn Seebeck coefficient from simulated data
|
|-- docs/
| |-- ARCHITECTURE.md # Full ENABLE architecture
| |-- DCT_SPEC.md     # Dynamic Connection Tensor specification
| `-- BACKPROP.md     # Local backprop algorithm in detail
|
|-- benches/
| `-- tensor_ops.rs   # Criterion benchmarks vs naive approach
|
|-- Cargo.toml
|-- .gitignore
`-- README.md
```

---

## Design Principles

| Principle | Description |
|-----------|-------------|
| **Minimum Parameters** | The cognitive graph uses only as many weights as needed to represent active knowledge |
| **Local Backprop** | Gradient computation is scoped to the subgraph that caused the failure |
| **Energy Proportionality** | Inactive nodes consume zero compute; only active connections are evaluated |
| **Physical Grounding** | Training signals come from real physics simulation (NVIDIA Isaac Sim / equiv), not from text |
| **Zero-Copy Integration** | All AXON types are consumed directly from shared memory without copying |
| **Deterministic Learning** | Given the same sandbox errors, ENABLE produces identical weight updates |

---

## Quick Start

```bash
git clone https://github.com/phoenixc13/enable-lib.git
cd enable-lib
cargo build --release
cargo test
cargo bench
```

### Basic usage

```rust
use enable_lib::{EnableEngine, DynamicConnectionTensor, CogGraph};

fn main() -> anyhow::Result<()> {
    // Initialize the ENABLE engine
    let mut engine = EnableEngine::new(EnableConfig {
        max_parameters: 10_000_000,   // 10M params max -- radically below LLM scale
        device: Device::SharedMemory, // AXON shared mem segment
        local_backprop: true,
    });

    // Load cognitive graph from AXON shared memory
    let mut cog_graph = CogGraph::from_axon_segment("/axon_main")?;

    // Run one MDC iteration: diverge -> validate -> prune -> refine
    let result = engine.iterate(&mut cog_graph)?;

    println!("Active nodes: {}", result.active_nodes);
    println!("Pruned branches: {}", result.pruned_branches);
    println!("Weight updates: {}", result.weight_updates);

    Ok(())
}
```

---

## Comparison with Conventional Deep Learning

| Feature | PyTorch / TensorFlow | ENABLE |
|---------|---------------------|--------|
| Parameter count | Billions to trillions | Thousands to millions (dynamic) |
| Backprop scope | Full network every step | Only failed subgraph |
| Training data | Human-labeled datasets | Physical simulation errors |
| Memory layout | Heap-allocated tensors | Zero-copy shared memory (AXON) |
| Energy cost | Massive GPU clusters | Proportional to active connections |
| Latency | Stochastic | Deterministic |
| Knowledge retention | Catastrophic forgetting | Frozen non-failing weights |
| Integration | Python APIs | Rust + AXON native types |

---

## Roadmap

### Phase 1 — Core Tensors (Current)
- [ ] `DynamicConnectionTensor` struct with runtime dimension expansion
- [ ] Active/inactive mask per element
- [ ] Basic tensor ops (matmul, elementwise, activation functions)
- [ ] Dtype system: F32, F64, I32, Bool

### Phase 2 — Cognitive Graph
- [ ] `CogGraph` with AXON bridge
- [ ] Node/Edge/Concept wrappers
- [ ] Local backprop engine
- [ ] Sandbox error feedback loop
- [ ] Connection pruner

### Phase 3 — MDC Integration
- [ ] Full MDC iteration loop
- [ ] APEX telemetry bridge
- [ ] Hardware acceleration (FPGA / Bismuth chip ISA)
- [ ] Criterion benchmarks vs PyTorch baseline

---

## Related Repositories

| Repository | Description |
|------------|-------------|
| [axon-lang](https://github.com/phoenixc13/axon-lang) | AXON language, compiler, runtime |
| enable-lib (this repo) | Dynamic Connection Tensor library |
| apex-middleware *(coming)* | Ultra-low latency IPC middleware |

---

## License

Proprietary — APSE Group. All rights reserved.

---

*APSE Group — Engineering Directorate of Strategic Semiconductors*
*Classification: Public Repository (Ecosystem Overview Only)*
