# Turn a tutorial video into a SKILL.md

A worked example of [making a skill from a video](../README.md#make-a-skill-from-a-video) with Claude Code, Codex or any agent that reads Agent Skills.

The video is a 12-second screen recording with no voice: three terminal screens that show how to check a Git patch before applying it. A transcript of it is empty. Everything it teaches is on screen, and two of its commands differ only in one flag.

The clip is in this repository, [`assets/demo/check-a-patch.mp4`](../assets/demo/check-a-patch.mp4). It is synthetic: three drawn screens, made for this page.

## 1. Run watchreel

```console
$ watchreel assets/demo/check-a-patch.mp4 --format md --out out
```

From 0.8.0 the text on screen is read only when asked: add `--ocr` (MCP `ocr=true`; `--ocr` only on 0.8.0 or newer), as the watchreel skill does when it makes a skill from a video. Real output of watchreel 0.5.1, which read it by default, on a Mac, with the list of key frames cut:

```markdown
# check-a-patch
local · 0:12

**Speech:** NO SPEECH DETECTED · source: local recognition (small on mps) · language: unknown
**Audio:** silence 100%

## Transcript
[0:00–0:12] (silence, no speech)

## On-screen text (rapidocr/PP-OCRv5 eslav (Latin+Cyrillic), on cpu)
[0:00–0:04] Step 1 of 3: see what the patch changes | $ git apply --stat changes.patch | src/app.py | 4 ++-- | 1 file changed, 2 insertions(+), 2 deletions(-)
[0:00–0:12] Check a patch before you apply it
[0:04–0:08] Step 2 of 3: check that it applies | $ git apply --check changes.patch | No output means the patch applies cleanly.
[0:08–0:12] Step 3 of 3: apply it | $ git apply changes.patch | $ git status --short | M src/app.py

## Key frames (40, in out/frames)
…
```

Through the MCP server the same report comes from `analyze_video`, and `get_frames` returns the frames as images.

## 2. Ask the agent for a skill

> Watch check-a-patch.mp4 in this folder and make a skill from it.

With the [watchreel skill](../skills/watchreel/SKILL.md) the agent reads the report, then opens the frames where a command is on screen and reads each command off the picture. OCR makes mistakes in options and file names, so the frame is what counts. Claude Code with the watchreel plugin opened the frames at 0:02, 0:06 and 0:10. Two of them:

| 0:02 | 0:06 |
|---|---|
| ![A terminal screen: Step 1 of 3, git apply --stat changes.patch and its output](../assets/demo/check-a-patch-stat.jpg) | ![A terminal screen: Step 2 of 3, git apply --check changes.patch](../assets/demo/check-a-patch-check.jpg) |
| `git apply --stat changes.patch` | `git apply --check changes.patch` |

These are watchreel's key frames, scaled down.

## 3. The draft

This is the `SKILL.md` Claude Code wrote from the clip, as it wrote it. It went to `skill/check-a-patch/SKILL.md` next to the report. The agent did not run the commands from the video, and it asked before installing the skill.

````markdown
---
name: check-a-patch
description: Check a git patch file before applying it - see what it changes, confirm it applies cleanly, then apply it. Use when asked to apply or review a .patch file in a git repo.
---

# Check a patch before you apply it

Source: check-a-patch.mp4 (local file, 0:12, no speech, on-screen terminal only). Made from the video with watchreel.

## Before you start
- A git repository and a patch file (the video uses `changes.patch`).

## Steps
1. See what the patch changes (video 0:00-0:04)
   ```
   git apply --stat changes.patch
   ```
   The video shows: `src/app.py | 4 ++--` and `1 file changed, 2 insertions(+), 2 deletions(-)`.
2. Check that it applies (video 0:04-0:08)
   ```
   git apply --check changes.patch
   ```
   No output means the patch applies cleanly.
3. Apply it (video 0:08-0:12)
   ```
   git apply changes.patch
   git status --short
   ```

## Check
`git status --short` lists the changed files as modified, in the video `M src/app.py`.

## Not covered by the video
- What to do when `git apply --check` prints errors.
- Undoing an applied patch.
````

Every step has the time it comes from. The commands matched the frames, so nothing is marked `VERIFY:`; a command the agent could not read exactly would be, with its time. What the video does not show is listed at the end and not filled in.

## What a transcript would miss

A tool that only fetches the transcript returns nothing for this clip. A tool that runs speech recognition without checking for speech can return invented text. watchreel says `NO SPEECH DETECTED` and gives the three screens with their commands and times.

Up to version 0.5.0 the three `git apply` commands here were merged into one line of on-screen text, because they differ only in an option. Since 0.5.1 command lines whose options differ are kept apart.
