//! enable-lib/src/bridge/mod.rs
//! AxonBridge -- zero-copy ingestion of AXON event streams into ENABLE tensors.
//! Converts raw AXON frames (spike trains, hypothesis vectors) into
//! DynamicConnectionTensor slices ready for the ComputationGraph.
//! APSE 1.1 -- ENABLE layer.

use crate::tensor::{DynamicConnectionTensor, Axis, Device, DType};
use crate::graph::{ComputationGraph, NodeId};

// ---------------------------------------------------------------------------
// AXON wire types  (mirrors axon-lang public ABI)
// ---------------------------------------------------------------------------

/// Compressed event emitted by an AXON neuron.
#[derive(Debug, Clone)]
pub struct AxonEvent {
  /// Neuron / feature index that fired.
  pub neuron_id: u32,
  /// Activation magnitude at fire time (f32 quantised to 16-bit wire).
  pub magnitude: f32,
  /// Simulation tick (microseconds since epoch).
  pub tick_us:   u64,
}

/// A batch of events for a single hypothesis window.
#[derive(Debug, Clone)]
pub struct AxonFrame {
  /// Hypothesis index this frame belongs to.
  pub hypothesis: u32,
  /// Events in this frame, sorted by tick_us ascending.
  pub events:     Vec<AxonEvent>,
  /// Feature space dimensionality (must match tensor width).
  pub n_features: u32,
}

// ---------------------------------------------------------------------------
// Bridge
// ---------------------------------------------------------------------------

/// Ingests AXON frames and materialises them into a ComputationGraph input node.
pub struct AxonBridge {
  device:     Device,
  dtype:      DType,
  /// How many hypotheses to buffer before emitting a tensor.
  batch_size: usize,
  buffer:     Vec<AxonFrame>,
}

impl AxonBridge {
  /// Create a new bridge targeting the given device.
  pub fn new(device: Device, dtype: DType, batch_size: usize) -> Self {
    Self {
      device,
      dtype,
      batch_size,
      buffer: Vec::with_capacity(batch_size),
    }
  }

  // -------------------------------------------------------------------------
  // Ingestion
  // -------------------------------------------------------------------------

  /// Push a single AXON frame into the bridge buffer.
  /// Returns `true` when the buffer is full and `flush()` should be called.
  pub fn push(&mut self, frame: AxonFrame) -> bool {
    self.buffer.push(frame);
    self.buffer.len() >= self.batch_size
  }

  /// Drain the buffer into a new input node inside `graph`.
  /// Shape: [batch_size, n_features, 1]  (Hypotheses × Features × Time=1)
  /// Returns `None` if the buffer is empty.
  pub fn flush(&mut self, graph: &mut ComputationGraph) -> Option<NodeId> {
    if self.buffer.is_empty() {
      return None;
    }

    // Determine feature width from the first frame.
    let n_features = self.buffer[0].n_features as usize;
    let n_hyp      = self.buffer.len();
    let shape      = vec![n_hyp, n_features, 1];

    // Add input node to graph (tensor allocated, data written below).
    let node_id = graph.add_input(shape.clone(), self.dtype, self.device);

    // Write event magnitudes into tensor data (sparse → dense projection).
    if let Some(node) = graph.node_mut(node_id) {
      for (h, frame) in self.buffer.iter().enumerate() {
        for ev in &frame.events {
          let f = (ev.neuron_id as usize).min(n_features - 1);
          // flat index: h * n_features + f  (time dim = 0)
          let idx = h * n_features + f;
          if idx < node.tensor.data_f32.len() {
            node.tensor.data_f32[idx] += ev.magnitude;
          }
        }
      }
    }

    self.buffer.clear();
    Some(node_id)
  }

  // -------------------------------------------------------------------------
  // Accessors
  // -------------------------------------------------------------------------

  /// Number of frames currently buffered.
  pub fn buffered(&self) -> usize { self.buffer.len() }

  /// Configured batch size.
  pub fn batch_size(&self) -> usize { self.batch_size }
}

// ---------------------------------------------------------------------------
// APEX output packet  (ENABLE → APEX)
// ---------------------------------------------------------------------------

/// Serialisable packet that ENABLE sends to APEX after each forward pass.
#[derive(Debug, Clone)]
pub struct EnablePacket {
  /// Output node values (flattened).
  pub output:      Vec<f32>,
  /// Shape of the output tensor.
  pub shape:       Vec<usize>,
  /// Iteration number from EnableEngine.
  pub iteration:   u64,
  /// Wall-clock timestamp (ms since Unix epoch).
  pub timestamp_ms: u64,
}

impl EnablePacket {
  /// Create a packet from a flattened output vector.
  pub fn new(
    output:       Vec<f32>,
    shape:        Vec<usize>,
    iteration:    u64,
    timestamp_ms: u64,
  ) -> Self {
    Self { output, shape, iteration, timestamp_ms }
  }

  /// Total number of elements.
  pub fn numel(&self) -> usize {
    self.shape.iter().product()
  }
}

impl std::fmt::Display for EnablePacket {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(
      f,
      "EnablePacket[iter={} shape={:?} numel={}]",
      self.iteration, self.shape, self.numel()
    )
  }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
  use super::*;
  use crate::graph::ComputationGraph;

  #[test]
  fn bridge_buffers_and_flushes() {
    let mut g = ComputationGraph::new();
    let mut bridge = AxonBridge::new(Device::Cpu, DType::F32, 2);

    let f1 = AxonFrame {
      hypothesis: 0,
      events: vec![
        AxonEvent { neuron_id: 0, magnitude: 1.0, tick_us: 100 },
        AxonEvent { neuron_id: 3, magnitude: 0.5, tick_us: 110 },
      ],
      n_features: 8,
    };
    let f2 = AxonFrame {
      hypothesis: 1,
      events: vec![
        AxonEvent { neuron_id: 2, magnitude: 0.8, tick_us: 120 },
      ],
      n_features: 8,
    };

    assert!(!bridge.push(f1));
    assert!( bridge.push(f2));  // batch full

    let node_id = bridge.flush(&mut g);
    assert!(node_id.is_some());
    assert_eq!(bridge.buffered(), 0);
  }

  #[test]
  fn packet_numel() {
    let p = EnablePacket::new(vec![0.0; 16], vec![2, 8], 1, 0);
    assert_eq!(p.numel(), 16);
  }
}
