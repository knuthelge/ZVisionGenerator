import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { GalleryAsset, JobContext, JobDownloadPlan } from '$lib/types';

const submitCutout = vi.hoisted(() => vi.fn());
const planCutout = vi.hoisted(() => vi.fn());
const requestConfirm = vi.hoisted(() => vi.fn());
const addToast = vi.hoisted(() => vi.fn());
const jobSubmitted = vi.hoisted(() => vi.fn());

vi.mock('$lib/api/gallery', () => ({ submitCutout, planCutout }));
vi.mock('$lib/components/molecules/confirm.svelte', () => ({ requestConfirm }));
vi.mock('$lib/state/toasts.svelte', () => ({ addToast }));
vi.mock('$lib/state/job.svelte', () => ({ jobStore: { jobSubmitted } }));

import { startCutout } from './cutout';

const asset = { id: 'out/a.png', filename: 'a.png', media_type: 'image', file_path: '/outputs/out/a.png' } as GalleryAsset;
const NOTHING: JobDownloadPlan = { parts: [], total_bytes: 0, space: null, unchecked: false, licences: [] };
const MATTE: JobDownloadPlan = {
  parts: [{ label: 'Background removal', model: 'matte', bytes: 548e6 }],
  total_bytes: 548e6,
  space: { path: '/hub', needed_bytes: 548e6, free_bytes: 512e9, enough: true },
  unchecked: false,
  licences: [],
};

describe('startCutout', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    planCutout.mockResolvedValue(NOTHING);
    requestConfirm.mockResolvedValue(true);
    submitCutout.mockResolvedValue({ job_id: 'j', queue_position: null } as JobContext);
  });

  it('submits an empty plan at once, without asking, and announces it', async () => {
    const job = await startCutout(asset);

    expect(planCutout).toHaveBeenCalledWith('out/a.png');
    expect(requestConfirm).not.toHaveBeenCalled();
    expect(submitCutout).toHaveBeenCalledWith('out/a.png');
    expect(jobSubmitted).toHaveBeenCalledWith(job);
    expect(addToast).toHaveBeenCalledWith('Removing the background of a.png', 'success');
  });

  it('asks before it downloads the models, then submits when the user agrees', async () => {
    planCutout.mockResolvedValue(MATTE);

    expect(await startCutout(asset)).not.toBeNull();

    expect(requestConfirm).toHaveBeenCalledTimes(1);
    expect(submitCutout).toHaveBeenCalledTimes(1);
  });

  it('submits nothing, and says nothing, when the user declines the download', async () => {
    planCutout.mockResolvedValue(MATTE);
    requestConfirm.mockResolvedValue(false);

    expect(await startCutout(asset)).toBeNull();

    expect(submitCutout).not.toHaveBeenCalled();
    expect(jobSubmitted).not.toHaveBeenCalled();
    expect(addToast).not.toHaveBeenCalled();
  });

  it('reports a server error in a toast and resolves to null', async () => {
    submitCutout.mockRejectedValue(new Error('a.png already has a transparent background.'));

    expect(await startCutout(asset)).toBeNull();

    expect(addToast).toHaveBeenCalledWith('Remove background failed: a.png already has a transparent background.', 'error');
    expect(jobSubmitted).not.toHaveBeenCalled();
  });

  it('reports a failed plan the same way, and submits nothing', async () => {
    planCutout.mockRejectedValue(new Error('Unknown image: out/a.png'));

    expect(await startCutout(asset)).toBeNull();

    expect(addToast).toHaveBeenCalledWith('Remove background failed: Unknown image: out/a.png', 'error');
    expect(submitCutout).not.toHaveBeenCalled();
  });

  it('says where a queued job stands', async () => {
    submitCutout.mockResolvedValue({ job_id: 'j', queue_position: 2 } as JobContext);

    await startCutout(asset);

    expect(addToast).toHaveBeenCalledWith('Background removal of a.png added to the queue as #2.', 'info');
  });

  it('returns null for a second call on the same file while the first is pending, and frees the file after', async () => {
    let release: (plan: JobDownloadPlan) => void = () => undefined;
    planCutout.mockReturnValueOnce(new Promise<JobDownloadPlan>((resolve) => { release = resolve; }));

    const first = startCutout(asset);
    expect(await startCutout(asset)).toBeNull();
    expect(planCutout).toHaveBeenCalledTimes(1);

    release(NOTHING);
    expect(await first).not.toBeNull();
    expect(await startCutout(asset)).not.toBeNull();
    expect(submitCutout).toHaveBeenCalledTimes(2);
  });
});
