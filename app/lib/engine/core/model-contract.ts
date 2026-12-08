import type * as tf from '@tensorflow/tfjs';
import type { EngineGraph } from './types';

/**
 * The runtime-facing model contract. Implementations live in `graph.ts`;
 * consumers (the parity gate, exporters) depend only on this interface so they
 * can run small synthetic graphs without a browser.
 */
export interface EngineGraphModel {
  readonly graph: EngineGraph;

  /** Run the graph. The caller owns the returned tensors. */
  run(input: tf.Tensor4D): tf.Tensor[];

  /** Release the tensors owned by the model. */
  dispose(): void;
}
