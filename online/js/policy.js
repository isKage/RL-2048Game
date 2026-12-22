/**
 * Browser-side inference for the post-decision TD-Afterstate n-tuple network.
 *
 * The checkpoint is 17 x 4-tuple lookup tables (15 values per cell, 15^4 =
 * 50,625 weights per tuple, 860,625 weights in total).  We pre-export the exact
 * float64 checkpoint to float32 (`data/weights.bin` + `data/model.json`) so the
 * browser can evaluate the very same greedy policy:
 *
 *     a* = argmax_a [ r(s, a) + U(afterstate(s, a)) ]
 *
 * with the canonical action order UP, RIGHT, DOWN, LEFT and strict ">" so ties
 * keep the lowest action index -- identical to src/post_decision/serving.py.
 */

import { ACTION_NAMES, gridEquals, slideValues } from "./engine.js";

const DEFAULT_DATA_URL = new URL("../data/", import.meta.url);
const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x12345678]).buffer)[0] === 0x78;

function decodeFloat32(buffer) {
  if (LITTLE_ENDIAN) return new Float32Array(buffer);
  // Rare big-endian host: decode explicitly as little-endian float32.
  const view = new DataView(buffer);
  const out = new Float32Array(buffer.byteLength / 4);
  for (let i = 0; i < out.length; i += 1) out[i] = view.getFloat32(i * 4, true);
  return out;
}

export class NtuplePolicy {
  /**
   * @param {object} manifest parsed data/model.json
   * @param {Float32Array} weights flattened row-major (numTuples * 15^4)
   */
  constructor(manifest, weights) {
    const net = manifest.network || {};
    this.manifest = manifest;
    this.numTuples = Number(net.numTuples);
    this.tupleLength = Number(net.tupleLength);
    this.numValues = Number(net.numValues);
    this.maxExponent = Number(net.maxExponent ?? 14);
    this.positionWeights = Array.from(net.positionWeights || [3375, 225, 15, 1], Number);
    this.tupleCells = (net.tupleCells || []).map((row) => Int32Array.from(row, Number));
    this.tupleWidth = this.numValues ** this.tupleLength;
    this.weights = weights;
    if (this.tupleCells.length !== this.numTuples) {
      throw new Error("模型清单里的 tupleCells 数量与 numTuples 不一致");
    }
    if (weights.length !== this.numTuples * this.tupleWidth) {
      throw new Error(
        `权重数量不匹配：期望 ${this.numTuples * this.tupleWidth}，实际 ${weights.length}`,
      );
    }
  }

  /** Load data/model.json + data/weights.bin (paths relative to online/). */
  static async load(dataUrl = DEFAULT_DATA_URL) {
    const manifestUrl = new URL("model.json", dataUrl);
    let response;
    try {
      response = await fetch(manifestUrl);
    } catch (error) {
      throw new Error("无法加载模型清单 data/model.json（请通过 HTTP(S) 访问本页面）");
    }
    if (!response.ok) {
      throw new Error(`无法加载模型清单 data/model.json（HTTP ${response.status}）`);
    }
    const manifest = await response.json();
    const net = manifest.network || {};
    const weightsUrl = new URL(net.weightsFile || "weights.bin", dataUrl);
    let weightResponse;
    try {
      weightResponse = await fetch(weightsUrl);
    } catch (error) {
      throw new Error("无法加载权重文件 data/weights.bin（请检查网络后重试）");
    }
    if (!weightResponse.ok) {
      throw new Error(`无法加载权重文件 data/weights.bin（HTTP ${weightResponse.status}）`);
    }
    const buffer = await weightResponse.arrayBuffer();
    const expected = Number(net.weightsByteLength || 0);
    if (expected && buffer.byteLength !== expected) {
      throw new Error(
        `权重文件长度不匹配：期望 ${expected} 字节，实际 ${buffer.byteLength} 字节`,
      );
    }
    return new NtuplePolicy(manifest, decodeFloat32(buffer));
  }

  /** Tile value -> 4-bit exponent (0 for an empty cell), as in the checkpoint. */
  _exponents(grid) {
    const exps = new Uint8Array(16);
    let index = 0;
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < 4; c += 1) {
        const value = grid[r][c];
        exps[index] = value > 0 ? 31 - Math.clz32(value) : 0;
        index += 1;
      }
    }
    return exps;
  }

  /** U(afterstate) = sum over the 17 n-tuple lookup tables. */
  _evaluateExponents(exps) {
    const { tupleCells, positionWeights, maxExponent, tupleWidth, weights } = this;
    const clamp = (value) => (value > maxExponent ? maxExponent : value);
    let total = 0;
    for (let t = 0; t < tupleCells.length; t += 1) {
      const cells = tupleCells[t];
      let address = 0;
      for (let k = 0; k < cells.length; k += 1) {
        address += clamp(exps[cells[k]]) * positionWeights[k];
      }
      total += weights[t * tupleWidth + address];
    }
    return total;
  }

  /**
   * Greedy action: argmax_a [reward + U(afterstate)] over legal actions.
   * @returns {Object|null} {action, label, value, scores}
   */
  chooseAction(board) {
    let bestAction = -1;
    let bestValue = -Infinity;
    const scores = [null, null, null, null];
    for (let action = 0; action < 4; action += 1) {
      const { grid: after, reward } = slideValues(board, action);
      if (gridEquals(after, board)) continue; // illegal / no-op
      const value = reward + this._evaluateExponents(this._exponents(after));
      scores[action] = value;
      if (value > bestValue) {
        bestValue = value;
        bestAction = action;
      }
    }
    if (bestAction < 0) return null; // terminal board
    return { action: bestAction, label: ACTION_NAMES[bestAction], value: bestValue, scores };
  }
}
