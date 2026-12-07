# Updates and reading records {#updates}

[中文](updates.md) · **English**

This page explains how the site is updated and where your saved notes and reading records live. Future work lives in the [roadmap](roadmap.en.md).

## How the site is updated {#how}

Notes go live once a change lands on the main branch and is deployed. To find something worth revisiting, see the home page’s [recent updates](../README.md#recently-updated). For the full list of changes, see the [commit history](https://github.com/tianyi-zhang-02/cooking-agi/commits/main/).

For project notifications, choose **Watch** on the [repository](https://github.com/tianyi-zhang-02/cooking-agi) and pick the activity you care about. To keep up with the author instead, choose **Follow** on [their profile](https://github.com/tianyi-zhang-02). Just want to come back to a note? Use “Save this page” under its title. No GitHub account needed.

The [README changelog](../README.md#changelog) covers earlier changes to the site. The planned “v1.0.0 · Interview prep” release won’t be published; existing features still work.

## Saved notes and reading records {#records}

- **Saved notes:** "Save this page" sits under a note's title; you'll find saved notes under "My reading" at the top right.
- **Reading records:** "My reading" shows which notes you read today and how often, and remembers where you stopped in each one.
- **Backups:** saved notes, reading history and reading positions share one JSON backup; importing merges, keeping the newer copy of each record.

These records stay in the current browser: no sign-up, and nothing is uploaded. Site updates don't deliberately reset records at the same browser and site address, and the backup format is versioned separately, so old backups still import.

This is not cloud sync. Export and import when changing devices, browsers or site addresses, or clearing site data. Simultaneous edits in several tabs are not guaranteed to all be saved. **Do not upload private backups to issues or the repository.**

## Known limits {#limits}

- Reading or saving a note does not mean you have learned it. There is no automatic grading or ability prediction.
- There are no accounts, cloud sync, offline caching or paid services. Export promptly if browser storage is unavailable.
- Automated checks and browser spot-checks don't mean every technical claim has been independently reviewed, or that GPU or hardware experiments were run.
