/**
 * Cosine similarity between two equal-length embedding vectors.
 *
 * Returns a value in the range [-1, 1] where 1 means identical direction.
 * For L2-normalized ArcFace embeddings, practical "same identity" thresholds
 * are typically in the 0.5 – 0.7 range.
 *
 * @throws if the vectors have different lengths.
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) {
    throw new Error(
      `cosineSimilarity: vectors must have equal length (got ${a.length} and ${b.length})`,
    );
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i += 1) {
    const av = a[i] as number;
    const bv = b[i] as number;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) {
    return 0;
  }
  return dot / denom;
}
