import { ApiError, detailFromText } from './client';
import type { VectoriseBody } from '$lib/state/vectorise';

export type { VectoriseBody };

/** An SVG and the number of shapes the server counted in it. */
export interface VectoriseResult {
  blob: Blob;
  shapes: number;
}

/**
 * Trace a picture to SVG. Nothing is saved: the SVG is the response.
 *
 * Throws an `ApiError` with the server's explanation when it refuses. Aborting *signal* rejects with the `AbortError` untouched.
 */
export async function vectoriseAsset(body: VectoriseBody, signal: AbortSignal): Promise<VectoriseResult> {
  const response = await fetch('/api/vectorise', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const text = await response.text().catch(() => response.statusText);
    const detail = detailFromText(text) || `Vectorise failed (${response.status})`;
    throw new ApiError(detail, response.status, detail);
  }
  const blob = await response.blob();
  return { blob, shapes: Number(response.headers.get('X-Shape-Count')) || 0 };
}
