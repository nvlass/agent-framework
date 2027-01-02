# Setup Notes

## System packages (Debian/Ubuntu) — required before building Python via asdf

Without these, the asdf Python build silently omits modules, leading to
`ModuleNotFoundError` or segfaults at runtime.

```bash
sudo apt install \
  build-essential \
  libssl-dev \
  libffi-dev \
  libreadline-dev \
  libsqlite3-dev \
  libbz2-dev \
  libncursesw5-dev \
  liblzma-dev \
  zlib1g-dev
```

After installing, rebuild Python:

```bash
asdf install python 3.13.x   # use whatever version you need
asdf reshim python
```

### What each package unlocks

| Package           | Python module / effect                        |
|-------------------|-----------------------------------------------|
| libssl-dev        | `ssl`, HTTPS via `requests`                   |
| libffi-dev        | `ctypes`, `cffi` — needed by many C extensions |
| libreadline-dev   | `readline` — input history / line editing     |
| libsqlite3-dev    | `sqlite3` — TodoDB, Journal, agent-memory     |
| libbz2-dev        | `bz2`                                         |
| libncursesw5-dev  | `curses`, also needed by readline             |
| liblzma-dev       | `lzma` / `xz`                                 |
| zlib1g-dev        | `zlib`, `gzip`                                |
| build-essential   | gcc/make — required to compile any C extension |

## Installing the packages

Run these from `assistant/`, in this order and in the Python environment that runs
the agent:

```bash
pip install -e "../mem[full]"    # agent-memory; see the extras below
                                 # original Pi Zero: skip, see further down
pip install -e ../tools
pip install -e ../mind
pip install -e ../patterns
pip install -e ../core
pip install -e .                 # the assistant itself
```

`-e` (editable) links to this checkout instead of copying it, so after a `git pull`
you only need to restart the agent. Install again when:

- a `pyproject.toml` changed: `git diff --stat ORIG_HEAD HEAD -- '*pyproject.toml'`
  right after the pull
- the repository moved, or you use a new virtualenv or Python version
- the packages were installed without `-e`: `pip show agent-core` prints
  `Editable project location` when they are linked

### Extras

The name in brackets adds optional dependencies, e.g. `"../mem[sqlite-vec,cli]"`.
Quote it, or zsh reads the brackets as a pattern.

| Package | Extra | Adds |
|---|---|---|
| `mem` | `sqlite-vec` | Vector search inside SQLite; light |
| `mem` | `chromadb` | ChromaDB vector search |
| `mem` | `clustering` | HDBSCAN, for finding patterns across memories |
| `mem` | `llama-cpp` | Local models inside agent-memory |
| `mem` | `full` | `chromadb`, `clustering` and `llama-cpp` |
| `mem` | `cli` | The `agent-memory` command |
| `mem`, `tools`, `mind`, `patterns` | `dev` | Test dependencies |

### Optional features of the assistant

The assistant has no extras; install what you use:

```bash
pip install textual                       # tui.py
pip install croniter                      # recurring scheduled tasks
pip install duckduckgo-search html2text   # web search, page fetching
pip install pdfminer.six                  # reading PDFs
```

### Original Pi Zero (ARMv6)

Skip `agent-memory`; the assistant then uses LiteMemory (keyword search, standard
library only). `agent-core` lists `agent-memory` as a dependency, so install
without dependencies:

```bash
pip install pyyaml
pip install --no-deps -e ../tools -e ../mind -e ../patterns -e ../core -e .
pip install html2text croniter                     # pages, recurring tasks
pip install --only-binary :all: "ddgs==9.14.3" "primp==1.2.3"   # web search
```

Install `ddgs` on its own: if it fails, pip installs nothing from that command.
Newer versions need a `primp` without an ARMv6 build, which pip would try to compile
with Rust. The builds come from piwheels, which Raspberry Pi OS uses by default, and
its `lxml` covers the system Python (3.11 or 3.13) but not 3.12.

LiteMemory has its own table and can't see a full database's memories. To move an
existing agent over, convert its memory database first, then point `db:` at the
new file (and set `memory_backend: lite`):

```bash
python import_to_lite.py backup/agent_memory.db agent_memory_lite.db
```

## Typing and pasting

Pasted text stays one message. In the TUI, Enter sends and Ctrl+J starts a new line
(Shift+Enter too, where the terminal supports it). In the plain console, a paste of
several lines is sent by pressing Enter on an empty line.

## Key YAML config options

| Key | Default | Description |
|-----|---------|-------------|
| `model` | deepseek-v4p1-flash | Default model for all tasks |
| `models:` | — | Per-task model overrides (conversation, curiosity, inner_voice, compaction, nudge) |
| `db` | assistant_memory.db | SQLite memory DB (omit or `--no-memory` to disable) |
| `data_db` | assistant_data.db | SQLite DB for todos, journal, scheduler, soul proposals |
| `effort` | — | `low`, `medium`, `high` or `ultra`: sets the limits below together — see Effort |
| `max_chars` | 32000 | Auto-compact context at this size |
| `max_output_tokens` | 8192 | Longest single reply, reasoning included |
| `read_chars` | 12000 / 20000 | Most text one web page / file read returns |
| `soul_chars` | 2000 | How much of the soul a work cycle sees |
| `reasoning_effort` | model's own | Fireworks only: `low` … `max`, or `none` |
| `reflect_interval` | 3600 | Background reflection every N seconds (requires db) |
| `curiosity_interval` | 0 | Background research every N seconds (0 = off) |
| `memory_backend` | auto | `chromadb`, `sqlite-vec` or `lite` (keyword search only) |
| `session_handoff` | false | Write a note at shutdown and resume from it at the next start |
| `wake_after_hours` | 6 | After this long switched off, brief the agent and hold overdue tasks (0 = off) — see Waking up below |
| `work_dir` | — | Enable file tools (read, write, edit, search, restore) inside this directory |
| `extraction_interval` | 0 | Save durable facts from the conversation every N turns (0 = off) |
| `critic_pass` | false | Check each idle turn for deference (requires `## Self-monitoring` in soul) |
| `meta_mind` | false | Experimental: let chat and work cycle see what the other is doing |
| `request_timeout` | 120 / 300 | Seconds per LLM request (cloud / local llama-server) |
| `sampling:` | — | Sampling overrides, local llama-server only |
| `nudge_interval` | 0 | Soul-consistency check every N seconds (0 = off, requires `## Self-monitoring` in soul) |
| `name` | — | Agent identity name — required for mailbox routing |
| `mailbox_db` | — | Shared SQLite path for inter-agent messaging — see Multi-agent section below |
| `spawn_roles:` | — | Named child-agent role definitions — see Multi-agent section below |
| `sandbox:` | — | Enable `python_exec` tool — see Sandbox section below |
| `commands:` | — | Your own scripts as tools — see Commands section below |
| `mail:` | — | Enable `send_email` tool, jailed to fixed recipients — see Mail section below |
| `work_cycle:` | — | Autonomous ReAct work sessions — see Work cycle section below |
| `log_level` | WARNING | Console log level (DEBUG/INFO/WARNING/ERROR) |

`assistant.yaml` documents every key in full.

## Keeping cloud costs down

- Most tokens are input: each step re-sends the soul, tool definitions and history.
  Providers bill an unchanged prompt prefix at a fraction of the price, so the
  prompt is ordered to keep that prefix stable.
- `log_level: INFO` logs prompt, cached and completion tokens for each Fireworks
  call: `grep usage assistant.log`. If cached stays at 0, something is wrong.
- Side calls (critic, inner voice, handoff, reflection, ...) reason at low effort on
  Fireworks. "Reply cut off" in the log means a call ran out of output tokens; if
  nothing in the reply was usable, it is tried once more with brief reasoning.
- The work cycle and curiosity both do background research. Running one is
  usually enough: `curiosity_interval: 0`, and `work_cycle.interval: 21600` for
  four cycles a day.

- A model's reasoning is sent back to it between tool calls, as reasoning models
  expect, and dropped from the chat history at your next message. DeepSeek's own
  API (not Fireworks) asks for it in every later request, so it may reject that.

## Effort

`effort:` sets how generous the agent's limits are, in one word:

| | unset | `low` | `medium` | `high` | `ultra` |
|---|---|---|---|---|---|
| History before compaction (`max_chars`) | 32,000 | 32,000 | 120,000 | 600,000 | 1,500,000 |
| Longest reply (`max_output_tokens`) | 8,192 | 8,192 | 16,384 | 65,536 | 131,072 |
| Steps per work cycle (`max_iterations`) | 8 | 8 | 15 | 25 | 40 |
| One page or file read (`read_chars`) | 12,000 / 20,000 | 12,000 | 30,000 | 60,000 | 100,000 |
| Soul seen by work cycles (`soul_chars`) | 2,000 | 2,000 | 10,000 | 50,000 | 50,000 |
| Reasoning (`reasoning_effort`) | model's own | low | model's own | model's own | max |
| `request_timeout` (seconds) | 120 | 120 | 300 | 600 | 900 |

About 4 characters make a token. `high` and `ultra` also tell the agent it has room
to be thorough, and need a model with a very large context window. A separate
`models: compaction:` model must be able to hold the longer history.

You can still set any of these yourself: your value wins over the level, whether it is
higher or lower, and startup lists the ones that differ.

```yaml
effort: high
max_chars: 300000        # smaller history than high gives
work_cycle:
  interval: 7200
  max_iterations: 30     # more steps than high gives
```

There is
no spending cap: set a limit with your provider. The map is `EFFORT_LEVELS` in
`assistant/config.py`. Local llama-server models ignore `effort`.

## Waking up

After `wake_after_hours` or more switched off, the agent is told how long it was
off, and nothing overdue runs by itself: one-off tasks wait until it chooses
`run_held_task` or `cancel_scheduled_task`, and recurring ones continue at their
next normal time. In daemon mode its first work cycle is spent deciding what still
matters. Tell it what happened, or what changed, with a note:

```bash
python main.py --config ada.yaml --wake-note "I ran out of credits. The job search is on pause."
```

The same applies if the clock jumps while it is running, e.g. a laptop that slept
or a Raspberry Pi that started before its time was set.

## Multi-agent

The assistant supports three complementary primitives for coordinating with other agents.

### Spawn — synchronous sub-task delegation

An agent can delegate a task to a specialist child agent and wait for the result.
The child runs, returns an answer, then terminates.

**When to use:** "Go research this and bring me a summary." The parent blocks until done.

**Configure in YAML:**

```yaml
name: agent_smith        # parent agent's identity

spawn_roles:
  researcher:
    soul: souls/researcher.txt   # relative to this config file
    tools: [web_search, fetch_readable, save_note]
  critic:
    soul: souls/critic.txt
    tools: []                    # pure reasoning, no tools
  analyst:
    soul: souls/analyst.txt
    tools: [web_search, fetch_readable]
    model: accounts/fireworks/models/deepseek-v4p1-flash   # optional LLM override
```

Once configured, the `spawn_agent` tool is automatically registered. The agent calls:

```
spawn_agent(role="researcher", task="Summarise recent papers on attention mechanisms")
```

Child tools are restricted to those declared in the role definition. The parent can
narrow further at spawn time but cannot grant tools not listed in the role.
Dangerous tools (`python_exec`, shell) are never auto-inherited.

### Mailbox — async peer-to-peer messaging

Two independently-running agents communicate via a shared SQLite database.
Messages persist until read; neither agent blocks.

**When to use:** Ongoing coordination between agents that run simultaneously —
e.g. Smith-Actor sends drafts to Smith-Critic, which queues feedback asynchronously.

**Configure in YAML (each agent's config file):**

```yaml
# agent_smith.yaml
name: agent_smith
mailbox_db: /shared/agents_mailbox.db   # absolute path, same file for all agents

# agent_critic.yaml
name: agent_critic
mailbox_db: /shared/agents_mailbox.db   # same DB, different name
```

Both `name` and `mailbox_db` must be set. Use an **absolute path** so agents
launched from different directories all find the same file.

Once configured, three tools are automatically registered:

| Tool | Description |
|------|-------------|
| `send_message(to, message, topic="")` | Send a message to another agent by name |
| `check_inbox(unread_only=True)` | List received messages (● = unread, ○ = read) |
| `reply_to_message(msg_id, message)` | Reply to a specific message (threads preserved) |

Unread messages are also **injected as background notes** at the start of each turn,
so the agent sees them without needing to call `check_inbox` explicitly.

### Conversations — bounded turn-taking

The same `name` + `mailbox_db` settings also enable structured dialogue: agents
alternate turns until one says it is done or `max_turns` is reached.

| Tool | Description |
|------|-------------|
| `talk_to` | Open a conversation with another agent |
| `talk_reply` | Take your turn, optionally closing the conversation |
| `talk_history` | Read a conversation |
| `talk_check` | List conversations waiting for you |

A pending turn takes priority over background work-cycle goals.

### Spawn vs Mailbox at a glance

| | Spawn | Mailbox |
|---|---|---|
| Direction | Parent → Child | Peer ↔ Peer |
| Blocking | Yes — parent waits for result | No — fire-and-forget |
| Child lifetime | Task duration only | N/A — both agents persist |
| Good for | Sub-task delegation | Ongoing coordination |

## Work cycle (autonomous ReAct sessions)

The assistant's autonomous mode. Every `interval` seconds it picks a goal and runs
a bounded reason→act→observe loop (agent-patterns `ReactLoop`) over its full tool
registry — the agent decides which tools to use and when it's done, instead of
following a fixed pipeline. **Disabled by default.**

Goal sources, rotated so no source starves the others:
1. **Scheduled prompts** (daemon mode) — `schedule_task` prompts run as one-shot goals
2. **Pending TODOs** — pick one, make concrete progress, `todo_note` / `todo_done`
3. **Research agenda** — active topics via `research_focus`, findings journaled
4. **Soul interests** — round-robin over `## Research interests`
5. **Dream/replay** (requires memory) — two memories with disjoint topics are
   sampled; the agent judges whether a genuine connection exists and saves it
   (tagged `association`) — "unrelated" is an accepted outcome

```yaml
work_cycle:
  interval: 3600        # 0/absent = off
  max_iterations: 8     # ReAct steps per cycle
  use_queue: false      # experimental: priorities + weighted lottery, not rotation
```

Outcomes are journaled (tag `work-cycle`), surfaced as background notes in the next
conversation turn, and fed through InnerVoice. `compact_context` and
`decide_soul_proposal` are excluded from autonomous use (the latter so the agent
can never approve its own soul proposals).

### Daemon mode (headless)

```bash
python main.py --config souls/ada.yaml --daemon
```

No interactive input: the agent is driven entirely by the work cycle, curiosity,
reflection, and scheduled tasks. Scheduled prompts are executed through the work
cycle rather than injected into a conversation. Combine with the `mail:` section
so the agent can reach you (e.g. a cron-scheduled "email a digest of today's
journal to nikos"). Stop with SIGTERM or Ctrl-C — suitable for a systemd service.

## Mail (send_email tool)

Jailed outbound email. **Disabled by default.** The agent addresses recipients by
alias only; the alias → address map is fixed in the YAML, so it can never mail an
arbitrary address. Subject newlines are stripped (no header injection), the From:
header is fixed, and a daily send cap applies. Delivery is via the local sendmail
binary with a fixed argument list (`sendmail -t -i`, `shell=False`) — postfix or
any sendmail-compatible MTA works.

```yaml
mail:
  recipients:
    nikos: nikos@example.org        # agent says "nikos", never the address
  from: ada@myserver.example.org
  subject_prefix: "[ada]"           # optional
  max_per_day: 20                   # default 20
  sendmail_path: /usr/sbin/sendmail # default
```

Requires a working local MTA (same setup as the news-agent digest — see
`examples/news-agent/README.md` for postfix notes).

## Commands (your own scripts as tools)

Turns a script into a tool without writing any code for it:

```yaml
commands:
  publish_story:
    description: Submit a finished story for the website. A human approves it first.
    run: [~/bin/publish_story, "{case}"]
    parameters:
      case:
        description: Which case, e.g. case01
        pattern: "case[0-9]{2}"      # or choices: [case01, case02]
    timeout: 60
    max_per_day: 3
```

- The command runs without a shell. A `{parameter}` must be a whole argument, and its
  whole value must match the pattern. Avoid patterns that allow a leading `-`, which
  many programs read as an option.
- The script can't be inside `work_dir`, where the agent could rewrite it.
- It gets `PATH`, `HOME` and the language settings, but no API keys.
- Exit with 0 and print what the agent should know. On any other exit code the agent is
  told it failed, with what was written to stderr.
- `max_per_day` is counted in memory, so a restart resets it.

## Sandbox (python_exec tool)

Lets the agent write and run Python code. **Disabled by default.** Opt-in per agent
via the `sandbox:` YAML section.

### 1. Install bubblewrap (recommended) or firejail

```bash
sudo apt install bubblewrap      # or: firejail
```

With bubblewrap, this is enough to start; sections 2 and 3 are optional:

```yaml
sandbox:
  work_dir: /path/to/agent/workdir   # the same folder as the file tools
  backend: bwrap
```

The code sees that folder and the system's own Python, not the rest of `/home`.
A `python:` inside a virtualenv works only if the virtualenv is in `work_dir`.

### 2. Create a dedicated unix user (recommended)

The agent runs as this user. Its home directory becomes the sandbox boundary.

```bash
sudo useradd -m -s /bin/bash agent_smith
sudo mkdir -p /home/agent_smith/work
sudo chown agent_smith:agent_smith /home/agent_smith/work
sudo chmod 755 /home/agent_smith/work   # assistant process (nvlass) needs traverse access
```

Install Python packages the agent needs as that user:

```bash
sudo -u agent_smith pip install numpy scipy   # or whatever is needed
```

### 3. Passwordless sudo for the agent's main user (optional)

If you run the *assistant process* as a different user (e.g. `nvlass`) but want
it to execute code as `agent_smith`, add a targeted sudoers rule:

```bash
sudo visudo -f /etc/sudoers.d/agent_smith
```

Add (replace `nvlass` with your username):

```
nvlass ALL=(agent_smith) NOPASSWD: /usr/bin/firejail
```

This allows only `firejail` to be run as `agent_smith`, nothing else.

### 4. Configure the YAML

```yaml
sandbox:
  work_dir: /home/agent_smith/work
  timeout: 120          # seconds per execution
  use_firejail: true
  unix_user: agent_smith   # omit if already running as agent_smith
```

### 5. What the sandbox prevents

| Threat | Mitigated? |
|--------|-----------|
| Network access | Yes (`--net=none`) |
| Reading other users' files | Yes (`--private=work_dir`) |
| Privilege escalation | Yes (`--noroot`) |
| Polluting /tmp | Yes (`--private-tmp`) |
| Writing outside work_dir | Yes (firejail home isolation) |
| Reading API keys from the environment | Yes (only PATH, language and time zone are passed) |
| Unlimited CPU/time | Yes (timeout parameter) |

### 6. What the sandbox does NOT prevent

- Computation-heavy loops consuming all CPU until timeout
- Writing large files inside work_dir (add a quota if needed: `sudo setquota -u agent_smith ...`)
- Reading files the unix user already has access to inside work_dir

## Known issues

- **readline segfault**: caused by `pip install readline` (third-party package).
  Uninstall it — Python uses its built-in readline when `libreadline-dev` was
  present at build time. Without it, readline is simply unavailable (no history),
  but the assistant runs fine.

- **`_ctypes` missing**: `libffi-dev` was not installed before the Python build.
  Fix: `sudo apt install libffi-dev && asdf install python <version>`.

- **ChromaDB/HDBSCAN on ARM (Pi Zero)**: these packages compile native extensions
  and are painful to build on ARMv6 / 512 MB RAM. Use LiteMemory instead — see
  "Original Pi Zero" above.
