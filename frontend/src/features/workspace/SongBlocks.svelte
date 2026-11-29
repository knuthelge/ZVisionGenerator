<script lang="ts">
  import { tick, untrack, type Snippet } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { keepCaretClear } from '$lib/actions/keepCaretClear';
  import { publishChildHeight } from '$lib/actions/publishChildHeight';
  import { Icon } from '$lib/components/atoms';
  import { ActionMenu, PromptTools, TextBoxHeader, type ActionMenuEntry, type ActionMenuItem } from '$lib/components/molecules';
  import { DragController, dragGrip } from '$lib/drag/controller.svelte';
  import { measureDrag } from '$lib/drag/dragDom';
  import type { StepperState } from '$lib/state/versions';
  import { refocusIfLost } from '$lib/focus';
  import { isCommandKey } from '$lib/keyboard';
  import { layout } from '$lib/state/layoutMode.svelte';
  import SongAnnouncer from './SongAnnouncer.svelte';
  import SongGap from './SongGap.svelte';
  import SongUndoButton from './SongUndoButton.svelte';
  import { namedWordsMessage, notMovedMessage, placedMessage, removedMessage, renamedMessage, undidMessage, type SongEdit, type SongEditKind } from './songEdit';
  import { SECTION_NAMES, add, duplicate, hasWords, lineCount, move, nameLead, parseSong, remove, serializeSong, setLead, setTag, setText, tagName, type Song } from '$lib/state/songBlocks';
  import { insertKey, moveKey, positionKeys, removeKey } from '$lib/state/songKeys';

  interface Props {
    /** The tagged lyrics text. The blocks are a view over it: every edit writes the whole text back through `oninput`. */
    value: string;
    /** What the lyrics box says when it holds nothing. */
    placeholder: string;
    /** The id of the element that says what the lyrics make (the status line). */
    describedby?: string;
    /** The tools at the right of the box's foot (Recent prompts). */
    tools?: Snippet;
    /** The tools at the left of the box's foot (the lyrics helper). */
    lead?: Snippet;
    /** Show the lyrics as one text with its [section] tags, not as blocks. */
    asText: boolean;
    /** The user switched the view; *on* is the new state. */
    onastext: (on: boolean) => void;
    /** The version shown was written by a helper: the heading carries a ✦. Typing in it makes it the user's, and the ✦ goes. */
    written?: boolean;
    /** The versions of the lyrics, stepped at the right end of the head, after Edit as text; null for none. */
    stepper?: StepperState | null;
    onstep?: (index: number) => void;
    /** The tools in each block's header, before its ⋯ menu; the block's position is given. */
    blockTools?: Snippet<[number]>;
    /** Clear the song; given only while the box holds something and no helper is running in it. */
    onclear?: () => void;
    /** What the lyrics helper is writing: the index of its section, 'song' for the whole song, null while it is idle. The box reads and changes nothing meanwhile. */
    busy?: number | 'song' | null;
    oninput: (text: string) => void;
  }

  let { value, placeholder, describedby, tools, lead, written = false, stepper = null, onstep, blockTools, asText, onastext, onclear, busy = null, oninput }: Props = $props();

  /** The sections the Add row offers directly; the rest are in its More menu. */
  const QUICK_NAMES = ['Verse', 'Chorus', 'Bridge', 'Outro'] as const;
  const BLANK_SECTION = 'Section';

  type MenuKind = 'actions' | 'type' | 'add' | 'insert' | 'name';

  let menu = $state<{ kind: MenuKind; index: number; anchor: HTMLElement } | null>(null);
  let renaming = $state<number | null>(null);
  let renameCancelled = false;
  // The last structural edit, which the Undo button takes back.
  let edit = $state<SongEdit | null>(null);
  // Says what a structural edit did to a screen reader, now that no line in the list does.
  let announcer = $state<ReturnType<typeof SongAnnouncer> | null>(null);
  let box: HTMLElement;
  let list = $state.raw<HTMLElement | null>(null);
  /** The elements of the list, in the order it draws them. */
  const listItems = (): HTMLElement[] => Array.from((list?.children ?? []) as Iterable<HTMLElement>);
  /**
   * The drag of a section by its grip: the item in the hand is the section's index, and what is kept of the text it was lifted from is
   * the one thing the page asks to be told about, since the sections it measured are gone when the text changes. The section that has just
   * been dropped wears the landed ring for a moment.
   */
  const drag = new DragController<number, { text: string }, number>({
    open: () => {
      if (list === null) return null;
      menu = null;
      return { root: box };
    },
    measure: (index, _root, press) => {
      const blocks = listItems();
      return { origin: blocks[index], start: measureDrag(blocks, index, press), data: { text: value } };
    },
    sliders: listItems,
    write: ({ from }, to) => moveBlock(from, to, `ws-lyrics-grip-${from}`),
    landedAs: (_run, to) => to,
    stale: (data) => list === null || data.text !== value,
    onfinished: ({ from }, to, moved) => {
      document.getElementById(`ws-lyrics-grip-${to}`)?.focus({ preventScroll: true });
      if (!moved) announcer?.say(notMovedMessage(nameOf(from)));
    },
  });

  /** The keys the sections were given by the last edit the box made itself, and the text that edit wrote: they describe that text only. */
  let kept = $state.raw<{ text: string; keys: string[] } | null>(null);
  let newKeys = 0;
  const song = $derived(parseSong(value));
  /**
   * One key per section. A section keeps its key through every edit the box makes (a move, an added or copied or removed or renamed
   * section, naming the untitled words, typing in its words), so its elements move with it. Any other text (typed tags, Edit as
   * text, a helper, a version, Undo, Clear) has no sections to follow, and its sections are keyed by place.
   */
  const keys = $derived(kept !== null && kept.text === value && kept.keys.length === song.blocks.length ? kept.keys : positionKeys(song.blocks.length));
  /** A section is in the hand, for the text on show: for any other text the drag has no sections to point at. A drag whose text is gone is over before the list is drawn for the new text. */
  const dragging = $derived(drag.data !== null && drag.data.text === value && drag.list.from !== null);
  /** What the list draws: the sections by their place, and while one is in the hand a slot where it would land. The section in the hand stays, hidden, so its grip keeps the gesture. */
  const rows = $derived.by((): { key: string; index: number }[] => {
    const all = song.blocks.map((_, index) => ({ key: keys[index], index }));
    if (!dragging || drag.list.landing === null) return all;
    const following = all.filter((row) => row.index !== drag.list.from)[drag.list.landing];
    const at = following === undefined ? all.length : all.indexOf(following);
    return [...all.slice(0, at), { key: 'slot', index: -1 }, ...all.slice(at)];
  });
  /** The words before the first tag are an untitled block of their own; an empty song has only that block. */
  const showLead = $derived(song.blocks.length === 0 || song.lead.text !== '');
  /** The lyrics helper is writing: the box can be read and nothing in it changes. */
  const locked = $derived(busy !== null);
  const blockBusy = (index: number): boolean => busy === 'song' || busy === index;

  // The edit is forgotten for good on the first lyrics text that is not the one it wrote, whoever wrote that text.
  $effect(() => {
    const current = value;
    untrack(() => {
      if (edit !== null && edit.after !== current) edit = null;
    });
  });

  // A section in the hand is put back when the helper starts writing, or the text changes under it (the sections it measured are gone).
  // The drag ends outside the effect: it redraws the list at once, which an effect may not ask for.
  $effect(() => {
    void value;
    void locked;
    untrack(() => {
      const ending = drag.cancelHeld;
      if (ending !== null) queueMicrotask(ending);
    });
  });

  $effect(() => () => drag.dispose());

  const nameOf = (index: number): string => tagName(song.blocks[index].tag) || BLANK_SECTION;
  const meta = (index: number): string => {
    const lines = lineCount(song.blocks[index]);
    return lines === 0 ? 'no words' : `${lines} ${lines === 1 ? 'line' : 'lines'}`;
  };

  /** The one way the lyrics are written. Nothing is written while the helper writes, or for the text that is there already; false then. */
  function write(text: string): boolean {
    if (locked || text === value) return false;
    oninput(text);
    return true;
  }

  /** A key no section has had. */
  const freshKey = (): string => `new-${newKeys++}`;

  /**
   * Write *next* as a structural edit that Undo can take back, and say *said* to a screen reader; false when nothing was written.
   * *nextKeys* are the keys of the sections of *next*: the current keys, mapped the way the edit maps the sections.
   */
  function change(kind: SongEditKind, next: Song, fields: Pick<SongEdit, 'name' | 'returnTo'>, said: string, nextKeys: string[]): boolean {
    const before = value;
    const keysBefore = keys;
    const after = serializeSong(next);
    if (!write(after)) return false;
    kept = { text: after, keys: nextKeys };
    edit = { kind, ...fields, before, after, keysBefore };
    announcer?.say(said);
    return true;
  }

  /** Bring the block *index* into view, and put the caret in its words where a finger is not made to raise its keyboard. */
  async function revealBlock(index: number): Promise<void> {
    await tick();
    const words = document.getElementById(`ws-lyrics-block-${index}`);
    words?.closest('[data-testid="song-block"]')?.scrollIntoView({ block: 'nearest' });
    if (!layout.coarse) words?.focus({ preventScroll: false });
  }

  /** Give the focus to the element *id* once the menu that held it has handed it back to its anchor. */
  async function focusSoon(id: string): Promise<void> {
    await tick();
    setTimeout(() => document.getElementById(id)?.focus(), 0);
  }

  /** Give the focus to the element *id* as soon as the blocks have been drawn again (no menu is in the way), and select its text when asked. */
  async function focusNow(id: string, select = false): Promise<void> {
    await tick();
    const el = document.getElementById(id);
    el?.focus();
    if (select && el instanceof HTMLInputElement) el.select();
  }

  /** Give the focus to block *index*'s ⋯ button, so the keys follow a block that moved. */
  function focusActions(index: number): Promise<void> {
    return focusSoon(`ws-lyrics-actions-${index}`);
  }

  /** Put the caret at the start of block *index*'s words, whatever the device: the user is typing there. */
  async function caretToBlock(index: number): Promise<void> {
    await tick();
    const words = document.getElementById(`ws-lyrics-block-${index}`) as HTMLTextAreaElement | null;
    words?.focus();
    words?.setSelectionRange(0, 0);
  }

  /**
   * Write an edit made by typing in the words of block *at* (-1 for the words before the first tag). A tag typed by hand cuts
   * the words into more blocks: the keys that follow it belong under it, so the caret goes to the new block. The words box
   * disappears when it is left empty, so the caret goes to the first block then.
   */
  function typed(at: number, apply: (song: Song) => Song): void {
    const text = serializeSong(apply(song));
    const after = parseSong(text);
    const added = after.blocks.length - song.blocks.length;
    const current = keys;
    if (!write(text)) return;
    // The words of a section changed and no section came or went: every section keeps its key, so no field is drawn again under the caret.
    if (added === 0) kept = { text, keys: current };
    if (added > 0) void caretToBlock(at + added);
    else if (at === -1 && after.lead.text === '' && after.blocks.length > 0) void caretToBlock(0);
  }

  /** The one way a section is added: after block *after* (-1 for above the first), then shown. *returnTo* is the control Undo gives the focus back to. */
  function addBlock(after: number, name: string, returnTo: string): void {
    if (change('add', add(song, after, name), { name, returnTo }, placedMessage(name, 'added', after + 1, song.blocks.length + 1), insertKey(keys, after + 1, freshKey()))) void revealBlock(after + 1);
  }

  function moveBlock(from: number, to: number, returnTo: string): boolean {
    const name = nameOf(from);
    return change('move', move(song, from, to), { name, returnTo }, placedMessage(name, 'moved', to, song.blocks.length), moveKey(keys, from, to));
  }

  /** Copy block *index* right under itself. */
  function duplicateBlock(index: number, returnTo: string): boolean {
    const name = nameOf(index);
    return change('duplicate', duplicate(song, index), { name, returnTo }, placedMessage(name, 'duplicated', index + 1, song.blocks.length + 1), insertKey(keys, index + 1, freshKey()));
  }

  /** Rename block *index*; Undo names the section as it was called before. */
  function renameBlock(index: number, name: string): void {
    const was = nameOf(index);
    change('rename', setTag(song, index, name), { name: was, returnTo: `ws-lyrics-type-${index}` }, renamedMessage(was, name), keys);
  }

  /** Give the untitled words the section *name*: they become the first block. */
  function nameWords(name: string): void {
    if (change('name', nameLead(song, name), { name, returnTo: 'ws-lyrics-name-lead' }, namedWordsMessage(name), [freshKey(), ...keys])) void focusSoon('ws-lyrics-type-0');
  }

  function removeBlock(index: number): void {
    const left = song.blocks.length - 1;
    const name = nameOf(index);
    if (!change('remove', remove(song, index), { name, returnTo: `ws-lyrics-actions-${index}` }, removedMessage(name), removeKey(keys, index))) return;
    void focusSoon(left > 0 ? `ws-lyrics-actions-${Math.min(index, left - 1)}` : 'ws-lyrics');
  }

  function undo(): void {
    if (edit === null) return;
    const taken = edit;
    if (!write(taken.before)) return;
    kept = { text: taken.before, keys: taken.keysBefore };
    edit = null;
    announcer?.say(undidMessage(taken));
    void focusSoon(taken.returnTo);
  }

  /**
   * Ctrl or ⌘ with Z anywhere in the box takes back the pending edit; with none pending (or while locked) the key keeps its typing meaning.
   * A section's name being typed keeps the key too: it is the field's own undo, and taking the edit back would move the focus out of it.
   */
  function onBoxKeydown(event: KeyboardEvent): void {
    if (!isCommandKey(event) || event.shiftKey || event.altKey || event.key.toLowerCase() !== 'z' || edit === null || locked) return;
    if (event.target instanceof Element && event.target.matches('.blk-rename')) return;
    event.preventDefault();
    undo();
  }

  /** ↑ and ↓ on a block's grip move it one place, and the focus follows it. */
  function onGripKeydown(event: KeyboardEvent, index: number): void {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const step = event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0;
    if (step === 0) return;
    event.preventDefault();
    if (moveBlock(index, index + step, `ws-lyrics-grip-${index}`)) void focusNow(`ws-lyrics-grip-${index + step}`);
  }

  function openMenu(kind: MenuKind, index: number, anchor: HTMLElement): void {
    menu = menu !== null && menu.kind === kind && menu.index === index ? null : { kind, index, anchor };
  }

  const nameItems = (pick: (name: string) => void, checkedName?: string, prefix = 'song-section'): ActionMenuItem[] =>
    SECTION_NAMES.map((name) => ({
      kind: 'item',
      id: `${prefix}-${name.toLowerCase()}`,
      label: name,
      ...(checkedName === undefined ? {} : { checked: name.toLowerCase() === checkedName.toLowerCase() }),
      onselect: () => pick(name),
    }));

  const menuItems = $derived.by((): ActionMenuEntry[] => {
    if (menu === null) return [];
    const { index } = menu;
    if (menu.kind === 'add') return nameItems((name) => addBlock(song.blocks.length - 1, name, 'ws-lyrics-add-more'));
    if (menu.kind === 'name') return nameItems(nameWords);
    if (menu.kind === 'insert') return nameItems((name) => addBlock(index - 1, name, `ws-lyrics-insert-${index}`));
    if (menu.kind === 'type') {
      const current = nameOf(index);
      return [
        { kind: 'heading', label: 'Section' },
        ...nameItems((name) => { renameBlock(index, name); void focusSoon(`ws-lyrics-type-${index}`); }, current),
        { kind: 'separator' },
        {
          kind: 'item',
          id: 'song-section-custom',
          label: 'Other name…',
          checked: !SECTION_NAMES.some((name) => name.toLowerCase() === current.toLowerCase()),
          onselect: () => { renameCancelled = false; renaming = index; void focusNow(`ws-lyrics-name-${index}`, true); },
        },
      ];
    }
    const here = `ws-lyrics-actions-${index}`;
    return [
      { kind: 'item', id: 'song-move-up', label: 'Move up', icon: 'up', disabled: index === 0, onselect: () => { if (moveBlock(index, index - 1, here)) void focusActions(index - 1); } },
      { kind: 'item', id: 'song-move-down', label: 'Move down', icon: 'down', disabled: index === song.blocks.length - 1, onselect: () => { if (moveBlock(index, index + 1, here)) void focusActions(index + 1); } },
      { kind: 'item', id: 'song-duplicate', label: 'Duplicate', icon: 'copy', onselect: () => { if (duplicateBlock(index, here)) void focusActions(index + 1); } },
      ...(index === 0 ? [{ kind: 'group' as const, id: 'song-add-above', label: 'Add a section above', items: nameItems((name) => addBlock(-1, name, here), undefined, 'song-above') }] : []),
      { kind: 'group', id: 'song-add-below', label: 'Add a section below', defaultOpen: layout.coarse, items: nameItems((name) => addBlock(index, name, here)) },
      { kind: 'separator' },
      { kind: 'item', id: 'song-remove', label: 'Remove', icon: 'trash', danger: true, onselect: () => removeBlock(index) },
    ];
  });

  const menuLabel = $derived(menu === null ? 'Section' : menu.kind === 'add' || menu.kind === 'insert' ? 'Add a section' : menu.kind === 'name' ? 'Name this section' : menu.kind === 'type' ? 'Section name' : 'Section actions');

  function closeMenu(): void {
    menu = null;
  }

  function commitName(index: number, name: string): void {
    renaming = null;
    if (!renameCancelled) renameBlock(index, name);
    renameCancelled = false;
    // The click or Tab that ended the rename moves the focus after this blur, so look once it has: only Enter and Escape leave it on nothing.
    setTimeout(() => void refocusIfLost(() => document.getElementById(`ws-lyrics-type-${index}`)), 0);
  }

  function onRenameKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter') { event.preventDefault(); (event.currentTarget as HTMLInputElement).blur(); }
    else if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); renameCancelled = true; (event.currentTarget as HTMLInputElement).blur(); }
  }
</script>

<!-- svelte-ignore a11y_no_static_element_interactions because Ctrl/⌘+Z is heard from every field and button in the box -->
<div
  class="ui-prompt-box song"
  data-testid="song-blocks"
  data-view={asText ? 'text' : 'blocks'}
  data-landing={dragging ? (drag.list.landing ?? undefined) : undefined}
  bind:this={box}
  use:publishChildHeight={{ selector: '[data-sticky-head]', name: '--song-head-h' }}
  use:keepCaretClear
  onkeydown={onBoxKeydown}
>
  <TextBoxHeader heading="Lyrics" sticky {stepper} stepperLabel="Lyrics versions" stepperDisabled={locked} {onstep}>
    {#snippet headingMark()}
      {#if written}<span class="star" role="img" aria-label="written by a helper"><Icon name="sparkle" size={12} /></span>{/if}
    {/snippet}
    {#snippet right()}
      <SongUndoButton {edit} {locked} onundo={undo} />
      <button
        type="button"
        id="ws-lyrics-as-text"
        class="ui-btn ui-btn-sm view-switch"
        aria-pressed={asText}
        disabled={locked}
        title="Show the lyrics as one text with its [section] tags, to edit them directly"
        onclick={() => { onastext(!asText); menu = null; renaming = null; }}
      >Edit as text</button>
    {/snippet}
  </TextBoxHeader>

  {#if asText}
    <label for="ws-lyrics" class="sr-only">Lyrics</label>
    <textarea
      id="ws-lyrics"
      class="song-text"
      {placeholder}
      aria-describedby={describedby}
      aria-busy={locked ? 'true' : undefined}
      readonly={locked}
      {value}
      use:autogrow={value}
      oninput={(e) => write(e.currentTarget.value)}
    ></textarea>
  {:else}
    <div class="song-body" class:song-empty={song.blocks.length === 0}>
      {#if showLead}
        <div class="blk blk-lead" data-testid="song-lead" aria-busy={busy === 'song' ? 'true' : undefined}>
          {#if song.lead.text !== ''}
            <div class="blk-head">
              <button
                type="button"
                id="ws-lyrics-name-lead"
                class="blk-type"
                class:open={menu?.kind === 'name'}
                aria-haspopup="menu"
                aria-expanded={menu?.kind === 'name'}
                disabled={locked}
                onclick={(e) => openMenu('name', -1, e.currentTarget)}
              >Name this section<Icon name="chevdown" size={11} /></button>
            </div>
          {/if}
          <textarea
            id="ws-lyrics"
            class="blk-text"
            aria-label={song.blocks.length === 0 ? 'Lyrics' : 'Lyrics before the first section'}
            aria-describedby={describedby}
            placeholder={song.blocks.length === 0 ? placeholder : ''}
            rows="1"
            readonly={locked}
            value={song.lead.text}
            use:autogrow={song.lead.text}
            oninput={(e) => typed(-1, (current) => setLead(current, e.currentTarget.value))}
          ></textarea>
        </div>
      {/if}
      {#if song.blocks.length > 0}
        <div class="song-list" bind:this={list}>
          {#each rows as row (row.key)}
            {#if row.key === 'slot'}
              <div class="drag-slot" data-testid="drag-slot" data-slide-key="slot" aria-hidden="true" style:height="{drag.list.size}px"></div>
            {:else}
              {@const index = row.index}
              {@const block = song.blocks[index]}
              {@const name = nameOf(index)}
              <div
                class="blk"
                class:inst={!hasWords(block)}
                data-testid="song-block"
                data-slide-key={row.key}
                data-section={name}
                data-dragging={dragging && drag.list.from === index ? 'true' : undefined}
                data-landed={drag.landed === index ? 'true' : undefined}
                aria-busy={blockBusy(index) ? 'true' : undefined}
              >
                <SongGap
                  gap={index}
                  label={index === 0 ? `Add a section before ${name}` : `Add a section between ${nameOf(index - 1)} and ${name}`}
                  first={index === 0 && !showLead}
                  open={menu?.kind === 'insert' && menu.index === index}
                  quiet={dragging}
                  {locked}
                  onadd={(anchor) => openMenu('insert', index, anchor)}
                />
                <div class="blk-head">
                  <button
                    type="button"
                    id={`ws-lyrics-grip-${index}`}
                    class="blk-grip ui-grip"
                    data-own-drag
                    aria-label={`Move section ${index + 1}: ${name}`}
                    aria-keyshortcuts="ArrowUp ArrowDown"
                    title="Drag to move, or press ↑ or ↓"
                    disabled={locked}
                    use:dragGrip={{ drag, item: index, enabled: !locked }}
                    onkeydown={(e) => onGripKeydown(e, index)}
                  >⠿</button>
                  {#if renaming === index}
                    <input
                      id={`ws-lyrics-name-${index}`}
                      class="blk-rename"
                      aria-label={`Name of section ${index + 1}`}
                      maxlength="40"
                      value={tagName(block.tag)}
                      onkeydown={onRenameKeydown}
                      onblur={(e) => commitName(index, e.currentTarget.value)}
                    />
                  {:else}
                    <button
                      type="button"
                      id={`ws-lyrics-type-${index}`}
                      class="blk-type"
                      class:open={menu?.kind === 'type' && menu.index === index}
                      aria-haspopup="menu"
                      aria-expanded={menu?.kind === 'type' && menu.index === index}
                      aria-label={`Section ${index + 1}: ${name}. Change it`}
                      disabled={locked}
                      onclick={(e) => openMenu('type', index, e.currentTarget)}
                    >{name}<Icon name="chevdown" size={11} /></button>
                  {/if}
                  <span class="blk-meta">{meta(index)}</span>
                  <div class="blk-tools">
                    {@render blockTools?.(index)}
                    <button
                      type="button"
                      id={`ws-lyrics-actions-${index}`}
                      class="ui-btn ui-btn-sm ui-btn-icon"
                      aria-haspopup="menu"
                      aria-expanded={menu?.kind === 'actions' && menu.index === index}
                      aria-label={`Actions for section ${index + 1}: ${name}`}
                      disabled={locked}
                      onclick={(e) => openMenu('actions', index, e.currentTarget)}
                    ><Icon name="more" size={15} /></button>
                  </div>
                </div>
                <textarea
                  id={`ws-lyrics-block-${index}`}
                  class="blk-text"
                  class:blk-empty={!hasWords(block)}
                  aria-label={`Words of section ${index + 1}: ${name}`}
                  placeholder="Add words, or it plays as instrumental"
                  rows="1"
                  readonly={locked}
                  value={block.text}
                  use:autogrow={block.text}
                  oninput={(e) => typed(index, (current) => setText(current, index, e.currentTarget.value))}
                ></textarea>
              </div>
            {/if}
          {/each}
        </div>
      {/if}
      <div class="blk-add" data-testid="song-add-row" role="group" aria-label="Add a section">
        <span class="blk-add-label">Add</span>
        {#each QUICK_NAMES as name (name)}
          <button type="button" class="ui-btn ui-btn-sm" data-action={`song-add-${name.toLowerCase()}`} disabled={locked} onclick={() => addBlock(song.blocks.length - 1, name, 'ws-lyrics-add-more')}><Icon name="plus" size={12} />{name}</button>
        {/each}
        <button
          type="button"
          id="ws-lyrics-add-more"
          class="ui-btn ui-btn-sm"
          aria-haspopup="menu"
          aria-expanded={menu?.kind === 'add'}
          disabled={locked}
          onclick={(e) => openMenu('add', -1, e.currentTarget)}
        >More<Icon name="chevdown" size={12} /></button>
      </div>
    </div>
  {/if}

  <PromptTools end={tools} {onclear} clearWhat="lyrics">{@render lead?.()}</PromptTools>
  <SongAnnouncer bind:this={announcer} />
</div>
<ActionMenu open={menu !== null} anchor={menu?.anchor ?? null} items={menuItems} label={menuLabel} align={menu?.kind === 'actions' ? 'end' : 'start'} onclose={closeMenu} />

<style>
  /* The box's own sizes. --song-head-h is measured from the Lyrics head and set from script. */
  .song {
    --song-gap: 12px;
    --song-top: 14px;
    /* How far a + band runs on under the next block's head background, below the head's controls. */
    --song-under-head: 6px;
    /* Rounds the head's top corners at rest. Clip is not a scroll container, so the head still sticks. */
    overflow: clip;
  }
  /* The focus ring belongs to the block or the control that has the focus, not to the whole box. */
  .song:focus-within { outline: none; }
  .star { display: inline-flex; align-items: center; margin-left: 5px; color: var(--color-primary-main); }
  /* Edit as text is quiet like the stepper's buttons, and teal while on (the pressed state of every toggle). */
  .view-switch:not([aria-pressed='true']) { background: transparent; color: var(--color-text-secondary); }
  .song-text { display: block; width: 100%; min-height: 120px; resize: none; padding: 9px 10px; border: 0; background: transparent; font-size: var(--text-content); line-height: 1.5; color: var(--color-text-primary); }
  .song-text:focus, .song-text:focus-visible { outline: none; }
  .song-text::placeholder { color: var(--color-zinc-600); }

  /* The + bands stack above the blocks and no further. */
  .song-body { isolation: isolate; display: flex; flex-direction: column; gap: var(--song-gap); padding: var(--song-top) 6px 6px; }
  /* A block scrolled into view lands below the stuck head. */
  .blk { position: relative; scroll-margin-top: calc(var(--song-head-h, 0px) + 8px); border-radius: var(--radius-md); background: color-mix(in srgb, var(--color-bg-surface) 60%, var(--color-bg-fill)); }
  /* A + that has the focus does not light the ring of the block it sits on. */
  .blk:focus-within:not(:has(> :global(.gap:focus))) { outline: 2px solid var(--color-primary-main); outline-offset: 1px; }
  .blk.inst { background: transparent; box-shadow: inset 0 0 0 1px var(--color-border-strong); }
  .blk-lead { background: transparent; }
  .blk[aria-busy='true'] { opacity: 0.6; }
  /* The sections are one list, so the slot of a section in the hand can sit first or last in it but never above the untitled words. */
  .song-list { display: flex; flex-direction: column; gap: var(--song-gap); }
  /* The section in the hand is a copy in the page; its own place is a hidden block that keeps its grip, and the slot shows where it lands. */
  .blk[data-dragging='true'] { display: none; }
  /* A dropped section's ring is the shared `[data-landed]` ring (global.css); an empty section keeps its inset line under it. */
  .blk.inst[data-landed='true'] { animation-name: song-landed-inst; }
  @keyframes song-landed-inst { from { box-shadow: inset 0 0 0 1px var(--color-border-strong), 0 0 0 3px var(--color-primary-main); } to { box-shadow: inset 0 0 0 1px var(--color-border-strong), 0 0 0 3px transparent; } }
  .blk-head { display: flex; align-items: center; gap: 6px; min-height: 30px; padding: 0 4px 0 2px; }
  /* Every child of a head stands over the + band that runs under its empty background, so the band takes only what is empty. */
  .blk-head > * { position: relative; z-index: 3; }
  /* The grip is the only place a block is dragged from; .ui-grip draws it. */
  .blk-grip:disabled { cursor: not-allowed; opacity: 0.5; }
  .blk-grip:focus-visible { outline: 2px solid var(--color-primary-main); outline-offset: -2px; }
  .blk-type { display: inline-flex; align-items: center; gap: 3px; max-width: 100%; height: 24px; padding: 0 6px; border-radius: var(--radius-xs); font-family: var(--font-heading); font-size: var(--text-meta); font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; color: var(--color-text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .blk-type :global(svg) { flex: none; color: var(--color-text-muted); }
  @media (hover: hover) { .blk-type:not(:disabled):hover { background: var(--color-bg-surface-hover); } }
  .blk-type.open { background: var(--color-bg-surface-hover); }
  .blk-type:focus-visible { outline: 2px solid var(--color-primary-main); outline-offset: -2px; }
  .blk-rename { height: 24px; width: 12em; max-width: 60%; padding: 0 6px; border: 1px solid var(--color-primary-main); border-radius: var(--radius-xs); background: var(--color-bg-base); font-size: var(--text-content); color: var(--color-text-primary); }
  .blk-rename:focus, .blk-rename:focus-visible { outline: none; }
  .blk-meta { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-meta); color: var(--color-text-muted); }
  .blk-tools { display: flex; align-items: center; gap: 2px; margin-left: auto; }
  .blk-text { display: block; width: 100%; resize: none; overflow: hidden; padding: 2px 12px 9px 12px; border: 0; background: transparent; font-size: var(--text-content); line-height: 1.5; color: var(--color-text-primary); }
  .blk-lead .blk-text { padding-top: 6px; padding-bottom: 6px; }
  .blk-lead .blk-head + .blk-text { padding-top: 2px; padding-bottom: 9px; }
  .song-body.song-empty .blk-lead .blk-text { min-height: 72px; }
  .blk-text.blk-empty { padding-top: 0; padding-bottom: 7px; }
  .blk-text:focus, .blk-text:focus-visible { outline: none; }
  .blk-text::placeholder { color: var(--color-zinc-600); }
  .blk-add { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: calc(6px - var(--song-gap)); padding: 2px 0 0 2px; }
  .blk-add-label { margin-right: 2px; font-size: var(--text-meta); font-weight: 600; color: var(--color-text-muted); }

  /* Touch: 16px text, below which iOS zooms into a field as it focuses, and targets a finger can hit. */
  @media (pointer: coarse) {
    .song { --song-gap: 16px; --song-top: 16px; --song-under-head: 28px; }
    .song-text, .blk-text, .blk-rename { font-size: 16px; }
    .blk-head { min-height: 44px; }
    .blk-type { height: 36px; padding: 0 10px; font-size: 12px; }
    .blk-meta { font-size: 12px; }
    .blk-tools :global(.ui-btn-icon) { width: 40px; height: 40px; }
    .blk-add :global(.ui-btn) { height: 36px; padding: 0 12px; }
    .blk-rename { height: 36px; }
  }
</style>
