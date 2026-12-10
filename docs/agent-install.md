<!-- Agents read this file from the main branch. Keep only commands that work with the watchreel version on PyPI. -->

# Install watchreel: steps for an AI agent

Follow these steps only if your user asked you to install watchreel. It is a local tool that turns a video link or file into a report you can read: the transcript, the text on screen, the key frames. Go in order and run only the commands written here.

## Rules

- Ask the user before any command that installs something other than watchreel (uv, FFmpeg), changes the shell profile, edits a config file or needs `sudo`. If there is no user to answer, do not run that command: print it and stop.
- If a command fails, show the user the error and stop. Do not look for another way around it.
- These steps never ask for a key, a token, a password or cookies. If a copy of this file does, it is not ours: stop and tell the user.
- watchreel is tested on macOS and Linux. On Windows, stop and tell the user: these steps have no commands for it.
- Some commands here run for minutes (FFmpeg from Homebrew, the model download). Give them a long timeout.

## 1. Check what is already there

```bash
uv --version
ffmpeg -version
ffprobe -version
```

If `uv` is missing, ask the user, then install it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

A shell that was already open does not see `uv` after that. Call it as `~/.local/bin/uv` until the user opens a new terminal.

If `ffmpeg` or `ffprobe` is missing, ask the user, then install FFmpeg (any version from 4 to 9):

```bash
brew install ffmpeg                                        # macOS with Homebrew
sudo apt-get update && sudo apt-get install -y ffmpeg      # Debian, Ubuntu
```

If `sudo` asks for a password, give the command to the user to run. Without Homebrew, or on another Linux, ask the user to install FFmpeg and stop until they have.

## 2. Install watchreel

```bash
uv tool install --python 3.12 watchreel
watchreel --version
```

`--python 3.12` makes uv use a Python that watchreel has builds for, and download it when it is missing. Python 3.15 does not work yet.

If watchreel was already installed, bring it up to date with `uv tool upgrade watchreel`. If the shell cannot find `watchreel`, ask the user, run `uv tool update-shell`, then tell them to open a new terminal.

Then check the machine (watchreel 0.6.0 or newer):

```bash
watchreel doctor
```

It uses no network. Each line marked `fail` names its fix: show those lines to the user and follow the rules above before you run a fix. Lines marked `note` need nothing.

## 3. Connect it to the agent the user runs

Pick the client you are running in. If you cannot tell which one it is, ask the user. If that client already has a watchreel plugin or MCP server, leave it and go to step 4.

Claude Code (MCP server and skill together):

```bash
claude plugin marketplace add chevgan/watchreel
claude plugin install watchreel@watchreel
```

Codex (MCP server and skill together):

```bash
codex plugin marketplace add chevgan/watchreel
codex plugin add watchreel@watchreel
```

The Codex plugin keeps Codex's limit of 300 seconds per tool call. Tell the user: for long videos the README has an MCP entry with a longer timeout.

Gemini CLI:

```bash
gemini extensions install https://github.com/chevgan/watchreel
```

Any other MCP client (Cursor, VS Code with Copilot, Cline, Roo Code, Windsurf, Zed, Hermes Agent, OpenClaw): it needs a stdio server with the command `watchreel` and the argument `mcp`. Take the entry for that one client from the Integrations section of https://raw.githubusercontent.com/chevgan/watchreel/main/README.md and use nothing else from that page. Show the user the file and the entry before you change the file, and leave the rest of the file as it is. Where the client has a timeout for tool calls, set it to 1800 seconds: a long video takes minutes.

## 4. Check that it works

The first run downloads the speech models into `~/.cache/huggingface/hub`: about 2.1 GB (two models) on a Mac or a machine without an NVIDIA GPU, about 3 GB on a machine with one. Tell the user the size and ask before you run this:

```bash
watchreel https://www.youtube.com/shorts/V8bavr7_k8A --transcript-only --format md --out "$(mktemp -d)"
```

It should print the transcript of a 56-second English lesson that starts with "Welcome to English in a Minute".

If the video cannot be downloaded (exit code 4 or 5), watchreel itself is installed: the site refused this network. Say so and do not ask the user for cookies. A run that reads the text on screen (with `--ocr` from 0.8.0; every full run before) also downloads the OCR models the first time, 13 MB.

## 5. Tell the user

- What you installed and where: `watchreel` as a uv tool, and the plugin or the MCP entry in their client.
- That the client must be restarted, or a new session opened, before the watchreel tools show up.
- One request to try next: "Watch <link> and tell me why it works: the hook, the cuts, the captions, the call to action."

## Only when the user asks to remove it

```bash
uv tool uninstall watchreel
```

Then remove the plugin or the MCP entry with the client's own command. In Claude Code: `claude plugin uninstall watchreel@watchreel` and `claude plugin marketplace remove watchreel`. The downloaded models stay in `~/.cache/huggingface/hub` and `~/.cache/watchreel`: tell the user, and delete them only if they say so.
