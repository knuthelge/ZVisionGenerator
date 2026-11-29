// Mock EventSource for vitest (jsdom does not implement EventSource)
class MockEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;

  // Tracks the most recently constructed instance — used by SSE tests
  static lastInstance: MockEventSource | null = null;
  static instances: MockEventSource[] = [];

  readonly CONNECTING = 0;
  readonly OPEN = 1;
  readonly CLOSED = 2;

  readyState = MockEventSource.CONNECTING;
  closeCalls = 0;
  url: string;
  withCredentials = false;

  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;

  private listeners: Map<string, Set<EventListener>> = new Map();

  constructor(url: string) {
    this.url = url;
    MockEventSource.lastInstance = this;
    MockEventSource.instances.push(this);
    setTimeout(() => {
      this.readyState = MockEventSource.OPEN;
      this.onopen?.(new Event('open'));
    }, 0);
  }

  addEventListener(type: string, listener: EventListener): void {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(listener);
  }

  removeEventListener(type: string, listener: EventListener): void {
    this.listeners.get(type)?.delete(listener);
  }

  close(): void {
    this.closeCalls += 1;
    this.readyState = MockEventSource.CLOSED;
  }

  // Test helper: emit an event programmatically
  emit(type: string, data: unknown): void {
    const event = new MessageEvent(type, { data: JSON.stringify(data) });
    this.listeners.get(type)?.forEach(l => l(event));
    if (type === 'message') this.onmessage?.(event);
  }

  // Test helper: simulate an EventSource transport error without closing it.
  emitError(): void {
    this.onerror?.(new Event('error'));
  }

  // Test helper: simulate a permanent failure (e.g. 404) — the browser sets CLOSED and does not retry.
  emitFatalError(): void {
    this.readyState = MockEventSource.CLOSED;
    this.onerror?.(new Event('error'));
  }
}

globalThis.EventSource = MockEventSource as unknown as typeof EventSource;

// Provide a fully-implemented in-memory localStorage for jsdom environments
// that do not implement all Storage methods (e.g. clear, key).
const _localStorageStore: Record<string, string> = {};
const localStorageMock: Storage = {
  getItem(key: string): string | null { return Object.prototype.hasOwnProperty.call(_localStorageStore, key) ? _localStorageStore[key] : null; },
  setItem(key: string, value: string): void { _localStorageStore[key] = String(value); },
  removeItem(key: string): void { delete _localStorageStore[key]; },
  clear(): void { Object.keys(_localStorageStore).forEach(k => { delete _localStorageStore[k]; }); },
  get length(): number { return Object.keys(_localStorageStore).length; },
  key(index: number): string | null { return Object.keys(_localStorageStore)[index] ?? null; }
};
Object.defineProperty(globalThis, 'localStorage', { value: localStorageMock, writable: true });

const _sessionStorageStore: Record<string, string> = {};
const sessionStorageMock: Storage = {
  getItem(key: string): string | null { return Object.prototype.hasOwnProperty.call(_sessionStorageStore, key) ? _sessionStorageStore[key] : null; },
  setItem(key: string, value: string): void { _sessionStorageStore[key] = String(value); },
  removeItem(key: string): void { delete _sessionStorageStore[key]; },
  clear(): void { Object.keys(_sessionStorageStore).forEach(k => { delete _sessionStorageStore[k]; }); },
  get length(): number { return Object.keys(_sessionStorageStore).length; },
  key(index: number): string | null { return Object.keys(_sessionStorageStore)[index] ?? null; }
};
Object.defineProperty(globalThis, 'sessionStorage', { value: sessionStorageMock, writable: true });

// jsdom does not implement ResizeObserver, which Svelte's bind:clientWidth/clientHeight use.
if (!('ResizeObserver' in globalThis)) {
  class MockResizeObserver {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
  }
  (globalThis as unknown as { ResizeObserver: typeof MockResizeObserver }).ResizeObserver = MockResizeObserver;
}

// jsdom does not implement media playback; its stubs only log "Not implemented". Quiet no-ops keep test output clean.
if (typeof HTMLMediaElement !== 'undefined') {
  HTMLMediaElement.prototype.pause = function pause(): void {};
  HTMLMediaElement.prototype.load = function load(): void {};
}

// jsdom does not implement scrollIntoView; a no-op keeps the code that reveals a new element running. A test that asserts the call replaces it.
if (typeof Element !== 'undefined' && typeof Element.prototype.scrollIntoView !== 'function') {
  Element.prototype.scrollIntoView = function scrollIntoView(): void {};
}
