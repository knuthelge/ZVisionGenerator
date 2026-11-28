import { vi } from 'vitest';
import type { AudioWorkflow, CuratedList, DeleteResult, DownloadItem, GalleryAsset, GalleryPage, JobContext, JobMemory, JobDownloadPlan, JobSnapshot, MoveResult, RecentMode, RecentPrompt, RowDownloadPlan, SavedVoice, SettingsPreset, VoiceDesignState, WorkflowMode, WorkspaceContext } from '$lib/types';
import { stubBrowseInfo, stubBrowseMediaUrl, stubBrowsePreviewUrl, stubBrowseSpriteUrl } from './pathBrowser';

// The API mocks of the Workspace page tests. A test file wires them in with `vi.mock(path, async () => ...)`
// factories that import this module, because `vi.mock` only hoists inside a test file.

export const workspaceApiMocks = {
  getWorkspaceContext: vi.fn<() => Promise<WorkspaceContext>>(),
  getWorkspaceCoreContext: vi.fn<() => Promise<WorkspaceContext>>(),
  submitGenerate: vi.fn<(formData: FormData) => Promise<JobContext>>(),
  planGenerate: vi.fn<(formData: FormData) => Promise<JobDownloadPlan>>(),
  getJobSnapshot: vi.fn<(jobId: string) => Promise<JobSnapshot>>(),
  parseUrlPrefill: vi.fn<() => Record<string, string>>(),
  checkReferencePaths: vi.fn<(paths: string[]) => Promise<string[]>>(),
  listJobs: vi.fn(async () => ({ active_job: null as JobSnapshot | null, queued_jobs: [] as JobSnapshot[] })),
  clearQueue: vi.fn(async () => ({ cancelled: [] as string[] })),
  cancelJob: vi.fn(async () => undefined),
  skipFirstRun: vi.fn(async () => ({ skipped: true })),
};

/** The plan of a job that downloads nothing: no dialog, the submit goes ahead. */
export const EMPTY_JOB_PLAN: JobDownloadPlan = { parts: [], total_bytes: 0, space: null, unchecked: false, licences: [] };

/** Lets a test pick the phone layout, or a touch screen at a wide width (`coarse`); the page reads them when it mounts. */
export const layoutProbe = { compact: false, coarse: false, tall: false };

export const configApiMocks = {
  updateConfig: vi.fn(async () => ({})),
};

export const browseApiMocks = {
  listDirectory: vi.fn(),
  browsePlaces: vi.fn(),
  createFolder: vi.fn(),
  browsePreviewUrl: vi.fn(stubBrowsePreviewUrl),
  browseMediaUrl: vi.fn(stubBrowseMediaUrl),
  browseSpriteUrl: vi.fn(stubBrowseSpriteUrl),
  browseInfo: vi.fn(stubBrowseInfo),
};

export const promptFileApiMocks = {
  inspectPromptFile: vi.fn(),
  writePromptFile: vi.fn(),
  appendPromptEntry: vi.fn(),
  createPromptFile: vi.fn(),
};

export const extendApiMocks = {
  inspectExtendSource: vi.fn(),
};

export const memoryApiMocks = {
  checkMemory: vi.fn<(body: Record<string, unknown>) => Promise<JobMemory | null>>(),
};

export const galleryApiMocks = {
  getGallery: vi.fn<(page?: number, filter?: string, sort?: string) => Promise<GalleryPage>>(),
  getGalleryAssets: vi.fn<(assetIds: string[]) => Promise<GalleryAsset[]>>(),
  deleteAssets: vi.fn<(assetIds: string[]) => Promise<DeleteResult>>(),
  moveAssets: vi.fn<(assetIds: string[], project: string | null) => Promise<MoveResult>>(),
  setStarred: vi.fn<(assetId: string, starred: boolean) => Promise<{ id: string; starred: boolean }>>(),
  submitHdr: vi.fn<(assetId: string, look: string) => Promise<JobContext>>(),
};

export const enhanceApiMocks = {
  enhancePrompt: vi.fn<(body: unknown) => Promise<void>>(),
};

export const presetApiMocks = {
  listPresets: vi.fn<() => Promise<SettingsPreset[]>>(),
  createPreset: vi.fn<(body: unknown) => Promise<SettingsPreset>>(),
  updatePreset: vi.fn<(mode: SettingsPreset['mode'], slug: string, body: unknown) => Promise<SettingsPreset>>(),
  renamePreset: vi.fn<(mode: SettingsPreset['mode'], slug: string, name: string) => Promise<SettingsPreset>>(),
  deletePreset: vi.fn<(mode: SettingsPreset['mode'], slug: string) => Promise<{ status: string }>>(),
};

/** The saved-voices API (`$lib/api/voices`); the address builders are the real ones, so a player gets its real source. */
export const voiceApiMocks = {
  listVoices: vi.fn<() => Promise<SavedVoice[]>>(),
  saveRecordingVoice: vi.fn<(form: FormData) => Promise<SavedVoice>>(),
  renameVoice: vi.fn<(slug: string, name: string) => Promise<SavedVoice>>(),
  deleteVoice: vi.fn<(slug: string) => Promise<{ status: string }>>(),
  planVoiceDesign: vi.fn(),
  submitVoiceDesign: vi.fn(),
  getDesignState: vi.fn<() => Promise<VoiceDesignState>>(),
  saveCandidate: vi.fn<(candidateId: string, name: string) => Promise<SavedVoice>>(),
  clearCandidates: vi.fn<() => Promise<{ status: string }>>(),
};

export const recentPromptsApiMocks = {
  getRecentPrompts: vi.fn<(query: string, mode: RecentMode) => Promise<{ entries: RecentPrompt[] }>>(),
  clearRecentPrompts: vi.fn<(mode: RecentMode) => Promise<{ deleted_count: number }>>(),
};

export const modelApiMocks = {
  getDownloads: vi.fn<() => Promise<{ items: DownloadItem[] }>>(),
  getDownloadPlan: vi.fn<(kind: string, name: string) => Promise<RowDownloadPlan>>(),
  deleteLora: vi.fn(),
};

/** The Discover LoRAs API: a model with nothing curated, the Hugging Face question unanswered. */
export const discoverApiMocks = {
  getCurated: vi.fn<(model: { family: string }) => Promise<CuratedList>>(),
  getHfList: vi.fn(),
  getHfRepo: vi.fn(),
  getHfCheck: vi.fn(),
  setDiscoverSettings: vi.fn(),
  setLoraTrigger: vi.fn(),
  startDiscoverDownload: vi.fn(),
};
