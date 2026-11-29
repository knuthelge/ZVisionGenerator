# Job log

The **Job log** is a side panel that lists the jobs that have finished, newest first. Open it with the clock button in the top bar, or press ++g++ then ++j++. It is where to look when a job failed and you want to know why; the likely causes are in [Troubleshooting](../reference/troubleshooting.md#a-job-failed).

![The Job log drawer with a cancelled and a completed job](../assets/screenshots/job-log.webp){ width="420" }

## Each row

A row shows the workflow, the model, the first line of the prompt, how long the job took and the files it made, with a mark for **Completed**, **Failed**, **Cancelled** or **Some runs failed**. Files moved or deleted since the job are left out. Click a file to open it in the viewer on the Workspace with that job's files. **Show details** expands a row to the failure text and how many runs failed.

**On a phone:** the clock button is at the right end of the top strip; see [Phones, tablets and other computers](devices.md#on-a-phone).

**All**, **Failed** and **Completed** narrow the list by how jobs ended. **Has files** shows the jobs with at least one file still where it was saved, and **No files** the jobs whose files were all moved or deleted, or that made none. Older jobs load as you scroll.

## Actions

- **Load settings** opens the Workspace with the settings that job used, with the model's defaults around them; a job made from an idea comes back in **Idea** mode with its idea and options. It is not offered for an upscale.
- **Copy error** copies the failure text of a job that has one.
- **Delete** removes one entry, and **Clear log** removes the whole log, after asking, under **All** only.

## What is kept

The log is kept in the app database in the [data folder](../reference/data-folder.md#job-log), so it survives a restart. Entries stay until you delete them or clear the log. Jobs removed from the queue before they started are not recorded.
