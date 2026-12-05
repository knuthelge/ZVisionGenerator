import { afterEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from './client';
import { vectoriseAsset, type VectoriseBody } from './vectorise';

afterEach(() => {
  vi.unstubAllGlobals();
});

const body: VectoriseBody = { asset_id: 'a.png', kind: 'logo', colours: 6, detail: 5, smoothness: 6 };
const SVG = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>';

function stub(response: Response) {
  const fetchMock = vi.fn(async () => response);
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

describe('vectoriseAsset', () => {
  it('posts the body as JSON with the abort signal', async () => {
    const fetchMock = stub(new Response(SVG, { status: 200, headers: { 'Content-Type': 'image/svg+xml', 'X-Shape-Count': '1' } }));
    const controller = new AbortController();

    await vectoriseAsset(body, controller.signal);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/vectorise');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body as string)).toEqual(body);
    expect(init.signal).toBe(controller.signal);
  });

  it('returns the SVG as a blob and the shape count from the header', async () => {
    stub(new Response(SVG, { status: 200, headers: { 'Content-Type': 'image/svg+xml', 'X-Shape-Count': '56' } }));

    const result = await vectoriseAsset(body, new AbortController().signal);

    expect(result.shapes).toBe(56);
    expect(result.blob.type).toBe('image/svg+xml');
    expect(await result.blob.text()).toBe(SVG);
  });

  it('counts no shapes when the header is missing or not a number', async () => {
    stub(new Response(SVG, { status: 200 }));
    expect((await vectoriseAsset(body, new AbortController().signal)).shapes).toBe(0);
    stub(new Response(SVG, { status: 200, headers: { 'X-Shape-Count': 'many' } }));
    expect((await vectoriseAsset(body, new AbortController().signal)).shapes).toBe(0);
  });

  it('rejects with an ApiError that carries the server\'s explanation', async () => {
    stub(new Response(JSON.stringify({ detail: "Field 'detail' must be an integer from 0 to 10." }), { status: 422 }));

    const error = await vectoriseAsset(body, new AbortController().signal).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 422, detail: "Field 'detail' must be an integer from 0 to 10." });
    // The message is what a user reads: no request line in front of it.
    expect((error as ApiError).message).toBe("Field 'detail' must be an integer from 0 to 10.");
  });

  it('names the status when the server gave no explanation', async () => {
    stub(new Response('', { status: 500 }));
    await expect(vectoriseAsset(body, new AbortController().signal)).rejects.toMatchObject({ status: 500, detail: 'Vectorise failed (500)' });
  });

  it('lets an abort through as an AbortError', async () => {
    const controller = new AbortController();
    vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => new Promise((_resolve, reject) => {
      init.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
    })));

    const pending = vectoriseAsset(body, controller.signal);
    controller.abort();

    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
  });
});
