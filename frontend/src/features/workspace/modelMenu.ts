import type { SelectOption } from '$lib/components/molecules/Select.svelte';
import type { ModelOption } from '$lib/types';

/**
 * Build the Model menu's options. A downloaded model is one line: its name. A model that is not downloaded gets a second line: the
 * download's progress while it runs (*downloadStatus*, e.g. `Downloading 42%`, or null when it has none), else its size
 * (`24 GB download`), else `Not downloaded`.
 */
export function modelMenuOptions(models: ModelOption[], downloadStatus: (model: ModelOption) => string | null): SelectOption[] {
  return models.map((model) => {
    const option: SelectOption = { value: model.id, label: model.label };
    if (model.downloaded === false) {
      const size = model.download_size_label ?? model.memory?.download_size_label;
      option.hint = downloadStatus(model) ?? (size ? `${size} download` : 'Not downloaded');
    }
    return option;
  });
}
