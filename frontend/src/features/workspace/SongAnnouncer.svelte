<script lang="ts">
  let message = $state('');
  let timer: ReturnType<typeof setTimeout> | undefined;

  /** Say *text* to a screen reader: the region is emptied first, so the same words twice are read twice. */
  export function say(text: string): void {
    clearTimeout(timer);
    message = '';
    timer = setTimeout(() => { message = text; }, 30);
  }

  $effect(() => () => clearTimeout(timer));
</script>

<!-- Always in the page, so the first message is read: a region that appears together with its text is often not announced. -->
<div class="sr-only" data-testid="song-announcer" aria-live="polite" aria-atomic="true">{message}</div>
