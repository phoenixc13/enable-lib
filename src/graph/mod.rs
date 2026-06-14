//! enable-lib/src/graph/mod.rs
//! ComputationGraph -- directed acyclic graph of DCT operations.
//! Each node holds a tensor; edges encode the forward/backward flow.
//! APSE 1.1 -- ENABLE layer.

use std::collections::HashMap;
use crate::tensor::{DynamicConnectionTensor, Axis, Device, DType};

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

/// Unique identifier for a node in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

/// A single computation node.
pub struct Node {
  pub id:     NodeId,
  pub tensor: DynamicConnectionTensor,
  pub op:     Op,
  pub inputs: Vec<NodeId>,
}

/// Supported primitive operations.
#[derive(Debug, Clone)]
pub enum Op {
  /// Leaf / parameter node (no predecessors).
  Input,
  /// Element-wise addition.
  Add,
  /// Matrix multiply:  A @ B  (batch over Hypotheses axis).
  MatMul,
  /// ReLU activation (in-place).
  ReLU,
  /// Softmax over the Features axis.
  Softmax,
  /// Mean-squared error loss.
  MSELoss,
  /// User-defined operation tag.
  Custom(String),
}

// ---------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------

/// Directed acyclic computation graph.
pub struct ComputationGraph {
  nodes:    HashMap<NodeId, Node>,
  order:    Vec<NodeId>,   // topological order (forward pass)
  next_id:  usize,
}

impl ComputationGraph {
  /// Create an empty graph.
  pub fn new() -> Self {
    Self {
      nodes:   HashMap::new(),
      order:   Vec::new(),
      next_id: 0,
    }
  }

  // -------------------------------------------------------------------------
  // Builder helpers
  // -------------------------------------------------------------------------

  /// Add an input (leaf) node backed by a DCT.
  pub fn add_input(
    &mut self,
    shape:  Vec<usize>,
    dtype:  DType,
    device: Device,
  ) -> NodeId {
    let id = self.alloc_id();
    let tensor = DynamicConnectionTensor::new(shape, dtype, device);
    self.insert(Node { id, tensor, op: Op::Input, inputs: vec![] });
    id
  }

  /// Add a binary Add node.
  pub fn add_add(
    &mut self,
    a: NodeId,
    b: NodeId,
    shape:  Vec<usize>,
    dtype:  DType,
    device: Device,
  ) -> NodeId {
    let id = self.alloc_id();
    let tensor = DynamicConnectionTensor::new(shape, dtype, device);
    self.insert(Node { id, tensor, op: Op::Add, inputs: vec![a, b] });
    id
  }

  /// Add a MatMul node.
  pub fn add_matmul(
    &mut self,
    a: NodeId,
    b: NodeId,
    shape:  Vec<usize>,
    dtype:  DType,
    device: Device,
  ) -> NodeId {
    let id = self.alloc_id();
    let tensor = DynamicConnectionTensor::new(shape, dtype, device);
    self.insert(Node { id, tensor, op: Op::MatMul, inputs: vec![a, b] });
    id
  }

  /// Add a ReLU node.
  pub fn add_relu(
    &mut self,
    src: NodeId,
    shape:  Vec<usize>,
    dtype:  DType,
    device: Device,
  ) -> NodeId {
    let id = self.alloc_id();
    let tensor = DynamicConnectionTensor::new(shape, dtype, device);
    self.insert(Node { id, tensor, op: Op::ReLU, inputs: vec![src] });
    id
  }

  // -------------------------------------------------------------------------
  // Forward pass
  // -------------------------------------------------------------------------

  /// Execute forward pass in topological order.
  /// Returns the NodeId of the last computed node (the output).
  pub fn forward(&mut self) -> Option<NodeId> {
    // We only re-apply in-place ops that are self-contained.
    // Full kernel dispatch would be wired here in a production build.
    for &id in &self.order.clone() {
      let op = self.nodes[&id].op.clone();
      match op {
        Op::ReLU => {
          if let Some(node) = self.nodes.get_mut(&id) {
            node.tensor.relu_inplace();
          }
        }
        _ => { /* placeholder for Add / MatMul kernels */ }
      }
    }
    self.order.last().copied()
  }

  // -------------------------------------------------------------------------
  // Backward pass
  // -------------------------------------------------------------------------

  /// Zero all gradients across every node.
  pub fn zero_grad(&mut self) {
    for node in self.nodes.values_mut() {
      node.tensor.zero_grad();
    }
  }

  // -------------------------------------------------------------------------
  // Introspection
  // -------------------------------------------------------------------------

  /// Number of nodes in the graph.
  pub fn len(&self) -> usize { self.nodes.len() }

  /// Retrieve a reference to a node.
  pub fn node(&self, id: NodeId) -> Option<&Node> {
    self.nodes.get(&id)
  }

  /// Topological order (forward pass sequence).
  pub fn topo_order(&self) -> &[NodeId] { &self.order }

  // -------------------------------------------------------------------------
  // Private
  // -------------------------------------------------------------------------

  fn alloc_id(&mut self) -> NodeId {
    let id = NodeId(self.next_id);
    self.next_id += 1;
    id
  }

  fn insert(&mut self, node: Node) {
    let id = node.id;
    self.nodes.insert(id, node);
    self.order.push(id);
  }
}

impl Default for ComputationGraph {
  fn default() -> Self { Self::new() }
}

impl std::fmt::Display for ComputationGraph {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    writeln!(f, "ComputationGraph [{} nodes]", self.nodes.len())?;
    for id in &self.order {
      if let Some(n) = self.nodes.get(id) {
        writeln!(f, "  [{:?}] op={:?} inputs={:?}", n.id, n.op, n.inputs)?;
      }
    }
    Ok(())
  }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn graph_builds_and_runs() {
    let mut g = ComputationGraph::new();
    let a = g.add_input(vec![4, 8], DType::F32, Device::Cpu);
    let b = g.add_relu(a, vec![4, 8], DType::F32, Device::Cpu);
    assert_eq!(g.len(), 2);
    let out = g.forward();
    assert_eq!(out, Some(b));
  }

  #[test]
  fn zero_grad_clears_all() {
    let mut g = ComputationGraph::new();
    g.add_input(vec![2, 4], DType::F32, Device::Cpu);
    g.zero_grad();
    assert_eq!(g.len(), 1);
  }
}
