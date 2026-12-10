<script lang="ts">
  import type { Snippet } from 'svelte';

  interface Props {
    class?: string;
    /** The bar's actions wait for an answer: announced to assistive technology. */
    busy?: boolean;
    children?: Snippet;
  }

  let { class: extraClass = '', busy = false, children }: Props = $props();
</script>

<!-- Every button in the bar is 36px; the one marked `main` takes the remaining width. -->
<div class="ui-action-bar {extraClass}" aria-busy={busy ? 'true' : undefined}>
  {@render children?.()}
</div>
