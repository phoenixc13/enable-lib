//! enable-lib -- Dynamic Connection Tensor Library
//!
//! The cognitive processing core of the APSE 1.1 ecosystem.
//! Replaces PyTorch/TensorFlow with minimal-parameter local backprop
//! operating on graph-native Dynamic Connection Tensors (DCTs).
//!
//! # Architecture
//!
//! ```text
//! EnableEngine
//!   |-- CogGraph        (global cognitive graph -- nodes, edges, concepts)
//!   |-- tensor::*       (Dynamic Connection Tensors)
//!   |-- backprop::*     (local backpropagation engine)
//!   |-- feedback::*     (sandbox error -> synthetic training signal)
//!   `-- bridge::*       (AXON zero-copy bridge, APEX telemetry)
//! ```
//!
//! APSE Group -- Engineering Directorate
//! License: Proprietary

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs, clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

pub mod tensor;
pub mod graph;
pub mod backprop;
pub mod feedback;
pub mod bridge;

use std::sync::{Arc, RwLock};

// Re-export primary types for ergonomic use
pub use tensor::{DynamicConnectionTensor, DType, Device, Axis, PruneReason};
pub use graph::{CogGraph, CogNode, CogEdge, CogConcept};
pub use backprop::{LocalBackprop, BackpropResult};
pub use feedback::{SyntheticSignal, FeedbackLoop};

// -----------------------------------------------------------------------
// EnableConfig
// -----------------------------------------------------------------------

/// Configuration for the ENABLE engine.
#[derive(Debug, Clone)]
pub struct EnableConfig {
    /// Hard cap on total active parameters across all DCTs.
    /// This is the key constraint that separates ENABLE from LLMs.
    pub max_parameters: usize,

    /// Target device for tensor storage.
    pub device: Device,

    /// Whether to run local backprop after each MDC iteration.
    pub local_backprop: bool,

    /// Threshold below which an edge weight is considered dead and pruned.
    pub prune_threshold: f32,

    /// Learning rate for local backprop weight updates.
    pub learning_rate: f32,
}

impl Default for EnableConfig {
    fn default() -> Self {
        Self {
            max_parameters:  10_000_000,  // 10M -- radically below LLM scale
            device:          Device::Heap,
            local_backprop:  true,
            prune_threshold: 0.01,
            learning_rate:   1e-3,
        }
    }
}

// -----------------------------------------------------------------------
// IterationResult
// -----------------------------------------------------------------------

/// Summary returned after one MDC iteration.
#[derive(Debug, Default)]
pub struct IterationResult {
    /// Number of active (non-pruned) nodes after this iteration.
    pub active_nodes: usize,

    /// Number of branches pruned by sandbox failures this iteration.
    pub pruned_branches: usize,

    /// Number of weight updates applied by local backprop.
    pub weight_updates: usize,

    /// Total active parameters across all DCTs.
    pub active_parameters: usize,

    /// Energy efficiency ratio: active_parameters / max_parameters.
    /// Closer to 0 means more of the network is dormant (energy-free).
    pub efficiency_ratio: f32,
}

// -----------------------------------------------------------------------
// EnableEngine
// -----------------------------------------------------------------------

/// Top-level ENABLE engine.
///
/// One `EnableEngine` instance manages the full cognitive processing
/// lifecycle: tensor allocation, graph maintenance, backprop, and
/// feedback signal processing.
pub struct EnableEngine {
    config:     EnableConfig,
    cog_graph:  Arc<RwLock<CogGraph>>,
    backprop:   LocalBackprop,
    feedback:   FeedbackLoop,
    iteration:  u64,
}

impl EnableEngine {
    /// Create a new ENABLE engine with the given configuration.
    pub fn new(config: EnableConfig) -> Self {
        tracing::info!(
            "ENABLE engine init | max_params={} | device={:?} | local_backprop={}",
            config.max_parameters, config.device, config.local_backprop
        );

        let cog_graph = Arc::new(RwLock::new(CogGraph::empty()));
        let backprop  = LocalBackprop::new(config.learning_rate, config.prune_threshold);
        let feedback  = FeedbackLoop::new();

        Self { config, cog_graph, backprop, feedback, iteration: 0 }
    }

    /// Load a `CogGraph` from an AXON shared memory segment.
    ///
    /// # Arguments
    /// - `segment_name`: POSIX shared memory segment name (e.g. `/axon_main`)
    ///
    /// # Errors
    /// Returns error if the segment is not found or the AXON type layout is incompatible.
    pub fn load_from_axon(&mut self, segment_name: &str) -> anyhow::Result<()> {
        tracing::info!("[enable] Loading CogGraph from AXON segment '{}'", segment_name);
        let graph = bridge::axon::load_from_segment(segment_name)?;
        *self.cog_graph.write().unwrap() = graph;
        Ok(())
    }

    /// Run one complete MDC iteration:
    ///
    /// 1. Read hypotheses from the CogGraph
    /// 2. Evaluate each active concept via sandbox (external call)
    /// 3. Collect sandbox errors as synthetic signals
    /// 4. Run local backprop on failed subgraphs
    /// 5. Prune dead connections
    /// 6. Return iteration summary
    pub fn iterate(
        &mut self,
        sandbox_results: &[feedback::SandboxOutcome],
    ) -> anyhow::Result<IterationResult> {
        self.iteration += 1;
        tracing::debug!("[enable] MDC iteration {}", self.iteration);

        let mut graph = self.cog_graph.write().unwrap();

        // Convert sandbox outcomes to synthetic training signals
        let signals: Vec<SyntheticSignal> = sandbox_results
            .iter()
            .filter_map(|outcome| self.feedback.process(outcome))
            .collect();

        tracing::debug!("[enable] {} synthetic signals from sandbox", signals.len());

        // Run local backprop for each failed signal
        let mut weight_updates = 0usize;
        let mut pruned_branches = 0usize;

        for signal in &signals {
            let result = self.backprop.apply(&mut graph, signal)?;
            weight_updates  += result.weights_updated;
            pruned_branches += result.connections_pruned;
        }

        // Collect statistics
        let active_nodes      = graph.active_node_count();
        let active_parameters = graph.active_parameter_count();
        let efficiency_ratio  = active_parameters as f32 / self.config.max_parameters as f32;

        // Warn if we're approaching the parameter cap
        if active_parameters > self.config.max_parameters * 9 / 10 {
            tracing::warn!(
                "[enable] Parameter budget at {:.0}% ({}/{})",
                efficiency_ratio * 100.0,
                active_parameters,
                self.config.max_parameters
            );
        }

        Ok(IterationResult {
            active_nodes,
            pruned_branches,
            weight_updates,
            active_parameters,
            efficiency_ratio,
        })
    }

    /// Access the current cognitive graph (read-only).
    pub fn cog_graph(&self) -> std::sync::RwLockReadGuard<'_, CogGraph> {
        self.cog_graph.read().unwrap()
    }

    /// Current iteration count.
    pub fn iteration(&self) -> u64 { self.iteration }

    /// Current engine configuration.
    pub fn config(&self) -> &EnableConfig { &self.config }
}
