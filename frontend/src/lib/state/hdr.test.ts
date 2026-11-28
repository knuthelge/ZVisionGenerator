import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '$lib/api/client';
import type { GalleryAsset, JobContext } from '$lib/types';

const submitHdr = vi.hoisted(() => vi.fn());
const addToast = vi.hoisted(() => vi.fn());
const jobSubmitted = vi.hoisted(() => vi.fn());

vi.mock('$lib/api/gallery', () => ({ submitHdr }));
vi.mock('$lib/state/toasts.svelte', () => ({ addToast }));
vi.mock('$lib/state/job.svelte', () => ({ jobStore: { jobSubmitted } }));

import { HDR_LOOKS, hdrLookLabel, isHdrCopy, startHdr } from './hdr';

const asset = { id: 'out/sea.mp4', filename: 'sea.mp4', media_type: 'video' } as GalleryAsset;

describe('the looks', () => {
  it('are Natural then Vivid, each with a one-line hint', () => {
    expect(HDR_LOOKS.map((look) => look.value)).toEqual(['natural', 'vivid']);
    expect(HDR_LOOKS.map((look) => look.label)).toEqual(['Natural', 'Vivid']);
    expect(HDR_LOOKS.every((look) => look.hint.length > 0)).toBe(true);
    expect(hdrLookLabel('vivid')).toBe('Vivid');
    expect(hdrLookLabel('subtle')).toBeNull();
    expect(hdrLookLabel(undefined)).toBeNull();
  });
});

describe('isHdrCopy', () => {
  it('is true for a file whose settings record an HDR look, and for nothing else', () => {
    expect(isHdrCopy({ ...asset, details: { generation: { hdr: { look: 'natural' } } } })).toBe(true);
    expect(isHdrCopy({ ...asset, details: { generation: { upscale: { factor: 2 } } } })).toBe(false);
    expect(isHdrCopy({ ...asset, details: {} })).toBe(false);
    expect(isHdrCopy(asset)).toBe(false);
  });
});

describe('startHdr', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    submitHdr.mockResolvedValue({ job_id: 'j', queue_position: null } as JobContext);
  });

  it('posts the file and the look, hands the job to the store and announces it at once', async () => {
    const job = await startHdr(asset, 'vivid');

    expect(submitHdr).toHaveBeenCalledWith('out/sea.mp4', 'vivid');
    expect(job).toEqual({ job_id: 'j', queue_position: null });
    expect(jobSubmitted).toHaveBeenCalledWith(job);
    expect(addToast).toHaveBeenCalledWith('Making an HDR copy of sea.mp4 (Vivid)', 'success');
  });

  it('says where a job waiting in the queue stands', async () => {
    submitHdr.mockResolvedValue({ job_id: 'j', queue_position: 2 } as JobContext);

    expect(await startHdr(asset, 'natural')).not.toBeNull();

    expect(addToast).toHaveBeenCalledWith('HDR copy of sea.mp4 added to the queue as #2.', 'info');
  });

  it('shows the server\'s reason and starts nothing when the file is refused', async () => {
    submitHdr.mockRejectedValue(new ApiError('Unprocessable', 422, 'sea.mp4 can’t be made HDR: it is already HDR.'));

    expect(await startHdr(asset, 'natural')).toBeNull();

    expect(addToast).toHaveBeenCalledWith('HDR copy failed: sea.mp4 can’t be made HDR: it is already HDR.', 'error');
    expect(jobSubmitted).not.toHaveBeenCalled();
  });

  it('ignores a second pick of a file while the first is being sent, and takes one again after', async () => {
    let answer: (job: JobContext) => void = () => {};
    submitHdr.mockReturnValue(new Promise<JobContext>((resolve) => { answer = resolve; }));

    const first = startHdr(asset, 'natural');
    expect(await startHdr(asset, 'vivid')).toBeNull();
    answer({ job_id: 'j', queue_position: null } as JobContext);
    await first;

    expect(submitHdr).toHaveBeenCalledTimes(1);
    submitHdr.mockResolvedValue({ job_id: 'k', queue_position: 1 } as JobContext);
    expect(await startHdr(asset, 'vivid')).not.toBeNull();
    expect(submitHdr).toHaveBeenCalledTimes(2);
  });
});
