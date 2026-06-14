//! Dynamic Connection Tensor (DCT)
//!
//! The fundamental data structure of ENABLE.
//! A DCT is a graph-backed tensor that:
//!   - Expands its dimensions at runtime when MDC diverges new hypothesis branches
//!   - Tracks which connections are active via a per-element boolean mask
//!   - Collapses pruned branches to reclaim compute and energy budget

use std::collections::HashMap;

// -----------------------------------------------------------------------
// Supporting types
// -----------------------------------------------------------------------

/// Supported data types for DCT values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit float (default for weights)
    F32,
    /// 64-bit float (high-precision physics computations)
    F64,
    /// 32-bit signed integer (indices, counters)
    I32,
    /// Boolean (mask values)
    Bool,
}

impl DType {
    /// Returns the size in bytes of one element.
    pub fn size_bytes(self) -> usize {
        match self {
            DType::F32  => 4,
            DType::F64  => 8,
            DType::I32  => 4,
            DType::Bool => 1,
        }
    }
}

/// Target storage device for tensor data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Standard heap allocation.
    Heap,
    /// AXON shared memory segment (zero-copy with APEX).
    SharedMemory,
    /// FPGA on-chip memory (future: Bismuth chip).
    Fpga,
}

/// Axis identifier for dimension expansion / contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The hypothesis dimension -- expanded when MDC calls `diverge`.
    Hypotheses,
    /// The feature dimension -- expanded when new knowledge domains join.
    Features,
    /// The time dimension -- for sequential cognitive state.
    Time,
    /// Custom axis by index.
    Custom(usize),
}

/// Reason why a branch was pruned.
#[derive(Debug, Clone)]
pub enum PruneReason {
    /// The AXON sandbox simulation failed for this branch.
    SandboxError,
    /// Edge weight fell below the prune threshold after local backprop.
    WeightDecay,
    /// Manual pruning triggered by the MDC engine.
    MdcOverride,
    /// Parameter budget exceeded; lowest-weight branches pruned first.
    BudgetExceeded,
}

// -----------------------------------------------------------------------
// ConnectionMask
// -----------------------------------------------------------------------

/// Per-element boolean mask tracking which connections are active.
///
/// Inactive connections contribute zero gradient and consume zero compute.
/// This is the mechanism that gives ENABLE its energy proportionality.
#[derive(Debug, Clone)]
pub struct ConnectionMask {
    data:   Vec<bool>,
    shape:  Vec<usize>,
    active: usize,  // cached count of `true` values
}

impl ConnectionMask {
    /// Create an all-active mask for a given flat size.
    pub fn all_active(size: usize) -> Self {
        Self { data: vec![true; size], shape: vec![size], active: size }
    }

    /// Create a mask from a shape, all active.
    pub fn from_shape(shape: &[usize]) -> Self {
        let size = shape.iter().product();
        Self { data: vec![true; size], shape: shape.to_vec(), active: size }
    }

    /// Deactivate a contiguous slice of elements (a branch).
    pub fn deactivate_range(&mut self, start: usize, end: usize) {
        for i in start..end.min(self.data.len()) {
            if self.data[i] { self.active -= 1; }
            self.data[i] = false;
        }
    }

    /// Return the number of active connections.
    pub fn active_count(&self) -> usize { self.active }

    /// Return the total number of connections (active + inactive).
    pub fn total_count(&self) -> usize { self.data.len() }

    /// Check if a specific index is active.
    pub fn is_active(&self, idx: usize) -> bool {
        self.data.get(idx).copied().unwrap_or(false)
    }
}

// -----------------------------------------------------------------------
// DynamicConnectionTensor
// -----------------------------------------------------------------------

/// A Dynamic Connection Tensor (DCT).
///
/// The core data structure of the ENABLE library. Unlike static matrices,
/// a DCT:
///   1. **Expands dimensions** at runtime when the MDC calls `diverge`
///   2. **Prunes branches** when sandbox validation fails
///   3. Tracks all of this via a `ConnectionMask`
///
/// Memory layout: flat Vec<f32> (or appropriate dtype) with multi-dim indexing.
#[derive(Debug)]
pub struct DynamicConnectionTensor {
    /// Logical shape of the tensor (may include inactive dimensions).
    shape:       Vec<usize>,
    /// Data type of the tensor values.
    dtype:       DType,
    /// Storage device.
    device:      Device,
    /// Flat storage for f32 values (primary dtype).
    data_f32:    Vec<f32>,
    /// Per-element active/inactive mask.
    mask:        ConnectionMask,
    /// Gradient buffer -- same shape as data, used during local backprop.
    gradient:    Vec<f32>,
    /// Branch registry: branch_id -> (start_flat_idx, end_flat_idx)
    branches:    HashMap<u32, (usize, usize)>,
    /// Monotonic branch counter.
    next_branch: u32,
}

impl DynamicConnectionTensor {
    /// Create a new zero-initialized DCT.
    pub fn zeros(shape: &[usize], dtype: DType, device: Device) -> Self {
        let size = shape.iter().product();
        Self {
            shape:       shape.to_vec(),
            dtype,
            device,
            data_f32:    vec![0.0; size],
            mask:        ConnectionMask::from_shape(shape),
            gradient:    vec![0.0; size],
            branches:    HashMap::new(),
            next_branch: 0,
        }
    }

    /// Initialize with Xavier uniform weights (good default for cognitive graphs).
    pub fn xavier_uniform(shape: &[usize], device: Device) -> Self {
        let size = shape.iter().product();
        let fan_in  = shape.first().copied().unwrap_or(1);
        let fan_out = shape.last().copied().unwrap_or(1);
        let limit   = (6.0_f32 / (fan_in + fan_out) as f32).sqrt();

        // Deterministic pseudo-random using LCG (no external crate needed)
        let mut state: u64 = 0xDEAD_BEEF_CAFE_1234;
        let mut data = Vec::with_capacity(size);
        for _ in 0..size {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = ((state >> 33) as f32) / (u32::MAX as f32);  // [0, 1)
            data.push(t * 2.0 * limit - limit);                  // [-limit, limit)
        }

        Self {
            shape:       shape.to_vec(),
            dtype:       DType::F32,
            device,
            data_f32:    data,
            mask:        ConnectionMask::from_shape(shape),
            gradient:    vec![0.0; size],
            branches:    HashMap::new(),
            next_branch: 0,
        }
    }

    // -------------------------------------------------------------------
    // Dimension management
    // -------------------------------------------------------------------

    /// Expand a dimension to accommodate new MDC hypothesis branches.
    ///
    /// The new elements are zero-initialized and marked active.
    /// Returns the branch_id that can be used to prune later.
    pub fn expand_dim(&mut self, axis: Axis, additional_capacity: usize) -> u32 {
        let axis_idx = self.resolve_axis(axis);
        let old_size = self.flat_size();

        // Expand the shape
        self.shape[axis_idx] += additional_capacity;
        let new_size = self.flat_size();
        let delta = new_size - old_size;

        // Append zero data and active mask entries
        self.data_f32.extend(std::iter::repeat(0.0).take(delta));
        self.gradient.extend(std::iter::repeat(0.0).take(delta));
        for _ in 0..delta {
            // Manually push to mask -- we bypass from_shape to avoid full rebuild
            self.mask.data.push(true);
            self.mask.active += 1;
        }

        // Register branch
        let branch_id = self.next_branch;
        self.next_branch += 1;
        self.branches.insert(branch_id, (old_size, new_size));

        tracing::debug!(
            "[dct] expand_dim axis={:?} +{} elements -> shape={:?} branch={}",
            axis, additional_capacity, self.shape, branch_id
        );

        branch_id
    }

    /// Prune a branch: deactivate its connections and zero its gradients.
    ///
    /// The data is retained in memory (for forensic backprop analysis)
    /// but the mask marks all elements as inactive, so they contribute
    /// zero gradient and consume zero compute in forward passes.
    pub fn prune_branch(&mut self, branch_id: u32, reason: PruneReason) {
        if let Some(&(start, end)) = self.branches.get(&branch_id) {
            self.mask.deactivate_range(start, end);
            // Zero gradients in pruned range
            for i in start..end {
                self.gradient[i] = 0.0;
            }
            tracing::debug!(
                "[dct] prune_branch id={} [{},{}) reason={:?} active={}/{}",
                branch_id, start, end, reason,
                self.mask.active_count(), self.mask.total_count()
            );
        } else {
            tracing::warn!("[dct] prune_branch: unknown branch_id={}", branch_id);
        }
    }

    // -------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------

    /// Get the logical shape.
    pub fn shape(&self) -> &[usize] { &self.shape }

    /// Get the dtype.
    pub fn dtype(&self) -> DType { self.dtype }

    /// Get the device.
    pub fn device(&self) -> Device { self.device }

    /// Total flat size (including inactive elements).
    pub fn flat_size(&self) -> usize { self.shape.iter().product() }

    /// Number of active (non-pruned) parameters.
    pub fn active_parameters(&self) -> usize { self.mask.active_count() }

    /// Number of branches currently registered.
    pub fn branch_count(&self) -> usize { self.branches.len() }

    /// Access flat data slice (read-only).
    pub fn data(&self) -> &[f32] { &self.data_f32 }

    /// Access flat data slice (mutable -- for optimizer weight updates).
    pub fn data_mut(&mut self) -> &mut [f32] { &mut self.data_f32 }

    /// Access gradient buffer (read-only).
    pub fn gradient(&self) -> &[f32] { &self.gradient }

    /// Access gradient buffer (mutable -- for backprop).
    pub fn gradient_mut(&mut self) -> &mut [f32] { &mut self.gradient }

    /// Access the connection mask.
    pub fn mask(&self) -> &ConnectionMask { &self.mask }

    // -------------------------------------------------------------------
    // Operations
    // -------------------------------------------------------------------

    /// Element-wise multiply by scalar, respecting the active mask.
    pub fn scale(&mut self, factor: f32) {
        for (i, v) in self.data_f32.iter_mut().enumerate() {
            if self.mask.is_active(i) {
                *v *= factor;
            }
        }
    }

    /// Apply ReLU activation in-place, respecting the active mask.
    pub fn relu_inplace(&mut self) {
        for (i, v) in self.data_f32.iter_mut().enumerate() {
            if self.mask.is_active(i) && *v < 0.0 {
                *v = 0.0;
            }
        }
    }

    /// Zero all gradients (called at the start of each backprop pass).
    pub fn zero_grad(&mut self) {
        for (i, g) in self.gradient.iter_mut().enumerate() {
            if self.mask.is_active(i) { *g = 0.0; }
        }
    }

    // -------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------

    fn resolve_axis(&self, axis: Axis) -> usize {
        match axis {
            Axis::Hypotheses   => 0,
            Axis::Features     => 1.min(self.shape.len().saturating_sub(1)),
            Axis::Time         => 2.min(self.shape.len().saturating_sub(1)),
            Axis::Custom(idx)  => idx.min(self.shape.len().saturating_sub(1)),
        }
    }
}

impl std::fmt::Display for DynamicConnectionTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DCT[shape={:?} dtype={:?} device={:?} active={}/{} branches={}]",
            self.shape, self.dtype, self.device,
            self.mask.active_count(), self.mask.total_count(),
            self.branches.len()
        )
    }
}
