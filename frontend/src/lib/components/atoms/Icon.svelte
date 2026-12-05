<script lang="ts" module>
  // 24×24 stroke paths (Heroicons outline style), keyed by purpose.
  const PATHS = {
    expand: 'M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5v-4m0 4h-4m4 0l-5-5',
    reuse: 'M4.6 15a8 8 0 1 0 .9-7.4M4 4v4h4M10.5 9v6l4.8-3z',
    more: 'M5 12h.01M12 12h.01M19 12h.01',
    'use-as': 'M21 3L10 14M21 3l-6.5 18-4-8-8-4z',
    upscale: 'M5 4h14a1 1 0 011 1v14a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1zM4 13h7v7',
    'folder-move': 'M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7zM9 13h7M13.5 10.5L16 13l-2.5 2.5',
    'image-plus': 'M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14M13 4H6a2 2 0 00-2 2v12a2 2 0 002 2h12a2 2 0 002-2v-7M18 3v6M15 6h6',
    bookmark: 'M6 4h12v17l-6-4-6 4z',
    selectall: 'M8 8h12v12H8zM4 16V4h12M11 14l2 2 4-4',
    // Drawn with `solid`, so the dots read at dock size.
    'more-dots': 'M5 10.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3zM12 10.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3zM19 10.5a1.5 1.5 0 110 3 1.5 1.5 0 010-3z',
    download: 'M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4',
    trash: 'M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16',
    image: 'M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z',
    info: 'M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z',
    close: 'M6 18L18 6M6 6l12 12',
    chevleft: 'M15 19l-7-7 7-7',
    arrowleft: 'M19 12H5m7-7-7 7 7 7',
    menu: 'M4 6h16M4 12h16M4 18h16',
    grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
    cog: 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zm7.4-3a7.4 7.4 0 0 0-.1-1l2-1.6-2-3.4-2.4 1a7.3 7.3 0 0 0-1.7-1l-.4-2.6H9.2L8.8 6a7.3 7.3 0 0 0-1.7 1l-2.4-1-2 3.4 2 1.6a7.4 7.4 0 0 0 0 2l-2 1.6 2 3.4 2.4-1c.5.4 1.1.7 1.7 1l.4 2.6h5.6l.4-2.6c.6-.3 1.2-.6 1.7-1l2.4 1 2-3.4-2-1.6c.1-.3.1-.7.1-1z',
    sliders: 'M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0M14 4v4M8 10v4M16 16v4',
    scissors: 'M6 3a3 3 0 110 6 3 3 0 010-6zM6 15a3 3 0 110 6 3 3 0 010-6zM20 4L8.12 15.88M14.47 14.48L20 20M8.12 8.12L12 12',
    chevright: 'M9 5l7 7-7 7',
    chevdown: 'M19 9l-7 7-7-7',
    chevup: 'M5 15l7-7 7 7',
    collapse: 'M11 17l-5-5 5-5M18 17l-5-5 5-5',
    uncollapse: 'M13 17l5-5-5-5M6 17l5-5-5-5',
    reset: 'M4 4v5h5M4.6 9A8 8 0 1 1 4 13',
    lock: 'M12 15v2m-6 4h12a2 2 0 002-2v-6a2 2 0 00-2-2H6a2 2 0 00-2 2v6a2 2 0 002 2zm10-10V7a4 4 0 00-8 0v4h8z',
    unlock: 'M8 11V7a4 4 0 118 0m-4 8v2m-6 4h12a2 2 0 002-2v-6a2 2 0 00-2-2H6a2 2 0 00-2 2v6a2 2 0 002 2z',
    dice: 'M5 4h14a1 1 0 011 1v14a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1zm3.5 4.5h.01m6.99 0h.01m-3.51 3.5h.01m-3.51 3.5h.01m6.99 0h.01',
    sparkle: 'M5 3v4M3 5h4M6 17v4m-2-2h4m5-16l2.286 6.857L21 12l-5.714 2.143L13 21l-2.286-6.857L5 12l5.714-2.143L13 3z',
    bolt: 'M13 10V3L4 14h7v7l9-11h-7z',
    plus: 'M12 4v16m8-8H4',
    list: 'M4 6h16M4 12h16M4 18h10',
    check: 'M5 13l4 4L19 7',
    alert: 'M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z',
    folder: 'M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z',
    cube: 'M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4',
    terminal: 'M8 9l3 3-3 3m5 0h3M5 20h14a2 2 0 002-2V6a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z',
    pause: 'M9 6v12M15 6v12',
    play: 'M8 5.5v13l10.5-6.5z',
    skip: 'M6 5.5v13l9-6.5zM18 5v14',
    stop: 'M8.5 7h7a1.5 1.5 0 011.5 1.5v7a1.5 1.5 0 01-1.5 1.5h-7A1.5 1.5 0 017 15.5v-7A1.5 1.5 0 018.5 7z',
    circle: 'M12 4.5a7.5 7.5 0 110 15 7.5 7.5 0 010-15z',
    'circle-dot': 'M12 4.5a7.5 7.5 0 110 15 7.5 7.5 0 010-15zM12 11a1 1 0 110 2 1 1 0 010-2z',
    'circle-x': 'M12 3.5a8.5 8.5 0 110 17 8.5 8.5 0 010-17zM9.5 9.5l5 5m0-5l-5 5',
    minus: 'M7 12h10',
    offline: 'M3 9a14 14 0 0118 0M6.5 12.5a9 9 0 0111 0M10 16a4 4 0 014 0M12 19.5h.01',
    waveform: 'M4 10v4M8 7v10M12 4v16M16 8v8M20 11v2',
    music: 'M9 18V5l12-2v13M9 18a3 3 0 11-6 0 3 3 0 016 0zM21 16a3 3 0 11-6 0 3 3 0 016 0z',
    speech: 'M8 10h.01M12 10h.01M16 10h.01M21 10c0 3.866-4.03 7-9 7a10.4 10.4 0 01-3.5-.6L3 18l1.4-3.5C3.5 13.2 3 11.7 3 10c0-3.866 4.03-7 9-7s9 3.134 9 7z',
    film: 'M4 5h16v14H4zM8 5v14M16 5v14M4 9h4M4 15h4M16 9h4M16 15h4',
    extend: 'M3 6h10v12H3zM15 12h6M18 9l3 3-3 3',
    home: 'M4 11l8-7 8 7v8a1 1 0 01-1 1h-5v-6h-4v6H5a1 1 0 01-1-1z',
    search: 'M11 5a6 6 0 110 12 6 6 0 010-12zM20 20l-4.5-4.5',
    edit: 'M4 20h4L19 9l-4-4L4 16z',
    up: 'M12 19V5M6 11l6-6 6 6',
    down: 'M12 5v14M6 13l6 6 6-6',
    file: 'M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8zM14 3v5h5',
    upload: 'M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12',
    drive: 'M4 14h16v5H4zM6 14l2-9h8l2 9M16 16.5h.01',
    copy: 'M8 8h10a2 2 0 012 2v10a2 2 0 01-2 2H8a2 2 0 01-2-2V10a2 2 0 012-2zM16 8V6a2 2 0 00-2-2H6a2 2 0 00-2 2v8a2 2 0 002 2h2',
    clock: 'M12 4a8 8 0 110 16 8 8 0 010-16zM12 8v4l2.5 2.5',
    // A clock with a counter-clockwise arrow: going back to earlier prompts (the Job log keeps the plain clock).
    history: 'M4 12a8 8 0 1 0 2.35-5.65L4 8.5M4 4v4.5h4.5M12 8v4l2.5 2.5',
    braces: 'M8 4H7a2 2 0 00-2 2v4a2 2 0 01-2 2 2 2 0 012 2v4a2 2 0 002 2h1M16 4h1a2 2 0 012 2v4a2 2 0 002 2 2 2 0 00-2 2v4a2 2 0 01-2 2h-1',
    tag: 'M3 7V4a1 1 0 011-1h3l11 11-5 5L3 7zM7 7h.01',
    volume: 'M4 10v4h3l4 3.5v-11L7 10H4zM15 9.5a4 4 0 010 5M17.5 7a7.5 7.5 0 010 10',
    'volume-off': 'M4 10v4h3l4 3.5v-11L7 10H4zM15.5 9.5l5 5m0-5l-5 5',
    fullscreen: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5',
    'fullscreen-exit': 'M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5',
    'frame-first': 'M3 6.5A1.5 1.5 0 014.5 5h8A1.5 1.5 0 0114 6.5v11a1.5 1.5 0 01-1.5 1.5h-8A1.5 1.5 0 013 17.5zM17 8v8M20.5 10v4',
    'frame-last': 'M10 6.5A1.5 1.5 0 0111.5 5h8A1.5 1.5 0 0121 6.5v11a1.5 1.5 0 01-1.5 1.5h-8a1.5 1.5 0 01-1.5-1.5zM7 8v8M3.5 10v4',
    brush: 'M18.5 3.5a2 2 0 012.9 2.9L12 15.8 8.2 12zM8.2 12c-2.6.2-4.2 1.7-4.2 4 0 1.3-.6 2.4-1.5 3.1C5 20.2 9.5 20 12 15.8',
    eraser: 'M7 20h13M5.2 16.8l-1.5-1.5a2 2 0 010-2.8l8.8-8.8a2 2 0 012.8 0l4.5 4.5a2 2 0 010 2.8L11 20H8.4zM8.5 9.5l6 6',
    undo: 'M9 14L4 9l5-5M4 9h10.5a5.5 5.5 0 010 11H11',
    crop: 'M6 2v14a2 2 0 002 2h14M18 22V8a2 2 0 00-2-2H2',
    'rotate-left': 'M4 11h8a1 1 0 011 1v8a1 1 0 01-1 1H4a1 1 0 01-1-1v-8a1 1 0 011-1zM19 15v-5a5 5 0 00-5-5H9m0 0l3-3m-3 3l3 3',
    'rotate-right': 'M12 11h8a1 1 0 011 1v8a1 1 0 01-1 1h-8a1 1 0 01-1-1v-8a1 1 0 011-1zM5 15v-5a5 5 0 015-5h5m0 0l-3-3m3 3l-3 3',
    'flip-horizontal': 'M3 7l5 5-5 5zM21 7l-5 5 5 5zM12 3v2M12 9v2M12 13v2M12 19v2',
    'swap-orientation': 'M5 3h5a1 1 0 011 1v10a1 1 0 01-1 1H5a1 1 0 01-1-1V4a1 1 0 011-1zM14 14h6a1 1 0 011 1v5a1 1 0 01-1 1h-6a1 1 0 01-1-1v-5a1 1 0 011-1zM15 4h1a3 3 0 013 3v3m0 0l-2-2m2 2l2-2',
    vector: 'M3 16h5v5H3zM16 3h5v5h-5zM5.5 16C5.5 9.5 9.5 5.5 16 5.5',
    compare: 'M12 3v18M5 4h14a1 1 0 011 1v14a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1zM12 9l5-5M12 15l8-8M14 20l6-6',
    exposure: 'M5 4h14a1 1 0 011 1v14a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1zM20 4L4 20M7 9h4M9 7v4M13 16h4',
    contrast: 'M12 3a9 9 0 110 18 9 9 0 010-18zM12 3v18M12 7.5h6M12 12h8.5M12 16.5h6',
    highlights: 'M8 15a4 4 0 118 0M12 5v2M5.6 8.6L7 10M18.4 8.6L17 10M3 15h2M19 15h2M5 19h14',
    shadows: 'M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z',
    saturation: 'M12 3c3 4 6 7.3 6 11a6 6 0 01-12 0c0-3.7 3-7 6-11z',
    vibrance: 'M10 6c2.4 3.1 4.8 5.8 4.8 8.8a4.8 4.8 0 01-9.6 0c0-3 2.4-5.7 4.8-8.8zM18 3v4M16 5h4M19 10v2M18 11h2',
    mixer: 'M12 3a5 5 0 110 10 5 5 0 010-10zM8.5 9a5 5 0 110 10 5 5 0 010-10zM15.5 9a5 5 0 110 10 5 5 0 010-10z',
    warmth: 'M14 14.8V5a2 2 0 00-4 0v9.8a4 4 0 104 0zM12 11v6',
    star: 'M11.049 2.927c.3-.921 1.603-.921 1.902 0l1.519 4.674a1 1 0 00.95.69h4.915c.969 0 1.371 1.24.588 1.81l-3.976 2.888a1 1 0 00-.363 1.118l1.518 4.674c.3.922-.755 1.688-1.538 1.118l-3.976-2.888a1 1 0 00-1.176 0l-3.976 2.888c-.783.57-1.838-.197-1.538-1.118l1.518-4.674a1 1 0 00-.363-1.118l-3.976-2.888c-.784-.57-.38-1.81.588-1.81h4.914a1 1 0 00.951-.69l1.519-4.674z',
  } as const;

  export type IconName = keyof typeof PATHS;
</script>

<script lang="ts">
  interface Props {
    name: IconName;
    size?: number;
    /** Filled with the current colour instead of stroked: the play glyph of the player, a starred star. */
    solid?: boolean;
    class?: string;
  }

  let { name, size = 16, solid = false, class: extraClass = '' }: Props = $props();
</script>

<svg
  class="shrink-0 {extraClass}"
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill={solid ? 'currentColor' : 'none'}
  stroke={solid ? 'none' : 'currentColor'}
  stroke-width="2"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"
><path d={PATHS[name]} /></svg>
