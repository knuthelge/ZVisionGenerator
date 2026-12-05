import { formatBytes } from '$lib/format';

/** What kind of picture is being traced; each picks VTracer settings on the server. */
export type VectoriseKind = 'illustration' | 'logo' | 'line_art' | 'poster';

/** The three slider values of a trace, in slider units. */
export interface VectoriseSettings {
  /** The most colours in the SVG, 2 to 64. Line art ignores it. */
  colours: number;
  /** How small a shape may be before it is dropped, 0 (only large shapes) to 10 (every speck). */
  detail: number;
  /** How much the outlines are simplified, 0 to 10. */
  smoothness: number;
}

/** The body of `POST /api/vectorise`. */
export interface VectoriseBody extends VectoriseSettings {
  asset_id: string;
  kind: VectoriseKind;
}

/** The kinds in the order the chips show them. */
export const VECTORISE_KINDS: readonly { id: VectoriseKind; label: string }[] = [
  { id: 'illustration', label: 'Illustration' },
  { id: 'logo', label: 'Logo' },
  { id: 'line_art', label: 'Line art' },
  { id: 'poster', label: 'Poster' },
];

export const COLOURS_RANGE = { min: 2, max: 64 } as const;
export const DETAIL_RANGE = { min: 0, max: 10 } as const;
export const SMOOTHNESS_RANGE = { min: 0, max: 10 } as const;

const DEFAULTS: Record<VectoriseKind, VectoriseSettings> = {
  illustration: { colours: 16, detail: 7, smoothness: 4 },
  logo: { colours: 6, detail: 5, smoothness: 6 },
  // Line art is black and white, so Colours is off; the value only has to be valid.
  line_art: { colours: 2, detail: 7, smoothness: 4 },
  poster: { colours: 64, detail: 4, smoothness: 4 },
};

/** Return the slider values a kind starts with (and returns to on a double-click). */
export function kindDefaults(kind: VectoriseKind): VectoriseSettings {
  return { ...DEFAULTS[kind] };
}

/** Whether a kind uses the Colours slider: Line art is black and white. */
export function usesColours(kind: VectoriseKind): boolean {
  return kind !== 'line_art';
}

/** Build the request body for tracing *assetId* as *kind* with *settings*. */
export function vectoriseBody(assetId: string, kind: VectoriseKind, settings: VectoriseSettings): VectoriseBody {
  return { asset_id: assetId, kind, colours: settings.colours, detail: settings.detail, smoothness: settings.smoothness };
}

/** Return the name the SVG downloads as: the picture's name with its extension swapped for `.svg`. */
export function svgFileName(filename: string): string {
  const dot = filename.lastIndexOf('.');
  return `${dot > 0 ? filename.slice(0, dot) : filename}.svg`;
}

/** Describe a trace's result, for example `56 shapes · 18 KB`. */
export function sizeLine(shapes: number, bytes: number): string {
  return `${shapes} ${shapes === 1 ? 'shape' : 'shapes'} · ${formatBytes(bytes)}`;
}

/** An SVG over this many bytes gets the large-file hint. */
export const LARGE_SVG_BYTES = 1024 * 1024;
export const LARGE_SVG_HINT = 'Large file: try Logo or more Smoothness';

/** How long after the last slider change a trace starts. */
export const TRACE_DELAY_MS = 300;
