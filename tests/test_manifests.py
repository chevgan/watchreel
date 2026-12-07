"""Release manifests agree with the package, so a release publishes one version everywhere."""

import json
import re
from importlib.metadata import version
from pathlib import Path

import yaml

from watchreel.mcp_server import DEFAULT_TIMEOUT_S

ROOT = Path(__file__).resolve().parent.parent


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_every_manifest_carries_the_package_version():
    server = load("server.json")
    versions = {
        "server.json": server["version"],
        "server.json packages[0]": server["packages"][0]["version"],
        ".claude-plugin/plugin.json": load(".claude-plugin/plugin.json")["version"],
        "plugin.json": load("plugin.json")["version"],
        "gemini-extension.json": load("gemini-extension.json")["version"],
        "integrations/hermes/plugin.json": load("integrations/hermes/plugin.json")["version"],
        "CITATION.cff": re.search(r"^version: (\S+)$", (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.MULTILINE).group(1),
        "bug_report.yml": re.search(r"placeholder: watchreel (\S+)$", (ROOT / ".github/ISSUE_TEMPLATE/bug_report.yml").read_text(encoding="utf-8"), re.MULTILINE).group(1),
    }
    assert versions == dict.fromkeys(versions, version("watchreel"))


def test_registry_launch_names_the_python():
    # uv can pick Python 3.15, for which ONNX Runtime has no build
    package = load("server.json")["packages"][0]
    assert package["runtimeHint"] == "uvx"
    assert {"type": "named", "name": "--python", "value": "3.12"} in package["runtimeArguments"]


def test_pypi_readme_images_point_at_this_release_tag():
    # PyPI cannot show README images by relative path; pyproject.toml rewrites them to the release tag.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    urls = re.findall(r"https://raw\.githubusercontent\.com/chevgan/watchreel/([^/]+)/assets/", pyproject)
    assert urls == [f"v{version('watchreel')}"]
    paths = re.findall(r'(?:src|srcset)="([^"]+)"', (ROOT / "README.md").read_text(encoding="utf-8"))
    assert paths and all(p.startswith("assets/") for p in paths)  # GitHub shows them from the repository


DOCS = ["README.md", "docs/reference.md", "docs/video-to-skill.md", "docs/agent-install.md", "bench/README.md", "CONTRIBUTING.md", "AGENTS.md", "SECURITY.md", "CHANGELOG.md", "integrations/hermes/README.md"]
LINK = re.compile(r'\]\(([^)\s]+)\)|(?:src|srcset|href)="([^"]+)"')


def local_links(text: str) -> list[str]:
    links = [a or b for a, b in LINK.findall(text)]
    return [t for t in links if not re.match(r"[a-z]+:|#", t)]


def test_links_inside_the_repository_point_at_files_that_exist():
    for doc in DOCS:
        for target in local_links((ROOT / doc).read_text(encoding="utf-8")):
            assert ((ROOT / doc).parent / target.split("#")[0]).exists(), f"{doc}: {target}"


def test_pypi_readme_has_no_relative_links():
    # On PyPI a relative link leads nowhere; pyproject.toml points them at this release on GitHub.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for pattern, replacement in re.findall(r"^pattern = '(.+)'\nreplacement = '(.+)'$", pyproject, re.MULTILINE):
        text = re.sub(pattern, replacement, text)
    assert local_links((ROOT / "README.md").read_text(encoding="utf-8"))
    assert local_links(text) == []
    assert set(re.findall(r"https://github\.com/chevgan/watchreel/blob/([^/]+)/", text)) == {f"v{version('watchreel')}"}


def test_readme_proves_ownership_of_the_registry_name():
    # The MCP Registry checks this line in the PyPI description of each version.
    name = load("server.json")["name"]
    assert f"<!-- mcp-name: {name} -->" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_skill_frontmatter_follows_agent_skills_spec():
    text = (ROOT / "skills/watchreel/SKILL.md").read_text(encoding="utf-8")
    front = text.split("---")[1]
    name = re.search(r"^name: (.+)$", front, re.MULTILINE).group(1)
    description = re.search(r"^description: (.+)$", front, re.MULTILINE).group(1)
    assert name == "watchreel" and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert 0 < len(description) <= 1024
    assert re.search(r"^license: ", front, re.MULTILINE) and re.search(r"^compatibility: ", front, re.MULTILINE)


def test_skill_card_has_a_short_description_and_icons_inside_the_skill_folder():
    # ClawHub and Codex read agents/openai.yaml. ClawHub drops a description over 300 characters,
    # takes an icon only from the skill folder and refuses one over 512 KiB.
    skill = ROOT / "skills/watchreel"
    card = yaml.safe_load((skill / "agents/openai.yaml").read_text(encoding="utf-8"))["interface"]
    assert card["display_name"] == "watchreel"
    assert 0 < len(card["short_description"]) <= 300
    for key in ("icon_small", "icon_large"):
        icon = (skill / card[key]).resolve()
        assert skill.resolve() in icon.parents and 0 < icon.stat().st_size <= 512 * 1024, card[key]


def test_claude_plugin_gives_openclaw_the_same_deadline_for_a_tool_call():
    """OpenClaw takes the server from this manifest and by default stops a request to it after 60 s."""
    server = load(".claude-plugin/plugin.json")["mcpServers"]["watchreel"]
    # Claude Code reads `timeout`, OpenClaw reads `requestTimeoutMs`; both are milliseconds.
    assert server["timeout"] == server["requestTimeoutMs"] == DEFAULT_TIMEOUT_S * 1000
    # The README gives the same number to someone who adds the server to OpenClaw by hand.
    assert f"requestTimeoutMs: {server['requestTimeoutMs']}" in (ROOT / "README.md").read_text(encoding="utf-8")


HERMES = "integrations/hermes"


def skill_parts(path: str) -> tuple[str, dict, str]:
    """Frontmatter before ``metadata:``, the parsed metadata, and the body of a SKILL.md."""
    _, front, body = (ROOT / path).read_text(encoding="utf-8").split("---\n", 2)
    return front.split("metadata:\n")[0], yaml.safe_load(front)["metadata"], body


def test_hermes_package_is_the_same_plugin_with_a_pinned_server():
    """The Hermes catalog installs integrations/hermes alone, so it repeats the root manifest."""
    root, hermes = load("plugin.json"), load(f"{HERMES}/plugin.json")
    extensions = hermes.pop("extensions")
    assert hermes == root
    # Hermes waits longer than the server's own analysis deadline, so the server's error reaches the agent.
    timeout = extensions["com.nousresearch.hermes"]["servers"]["watchreel"]["timeout"]
    assert timeout > DEFAULT_TIMEOUT_S
    # Hermes drops a server whose entry has a field outside the Agent Plugins v1 stdio set.
    config = load(f"{HERMES}/mcp.json")
    assert config == {"$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json", "mcpServers": config["mcpServers"]}
    assert list(config["mcpServers"]) == ["watchreel"]
    server = config["mcpServers"]["watchreel"]
    assert set(server) == {"type", "command", "args", "env", "cwd"} and server["type"] == "stdio"
    assert server["command"] == "uv"
    assert server["args"][-3:] == [f"watchreel=={version('watchreel')}", "watchreel", "mcp"]
    # ONNX Runtime sends telemetry unless this is set; the README says the package turns it off.
    assert server["env"] == {"ORT_DISABLE_TELEMETRY": "1"}
    # Without roots a relative out_dir is taken from the working directory: the data folder, not the plugin's.
    assert server["cwd"] == "${PLUGIN_DATA}"
    readme = (ROOT / HERMES / "README.md").read_text(encoding="utf-8")
    assert " ".join(["uv", *server["args"]]) in readme
    # Every version in the README is this release, except the Hermes floor.
    assert set(re.findall(r"\b\d+\.\d+\.\d+\b", readme)) == {version("watchreel"), "0.23.0"}
    assert f"up to {timeout} seconds" in readme and f"after {DEFAULT_TIMEOUT_S:g} seconds" in readme
    assert "ORT_DISABLE_TELEMETRY=1" in readme
    assert (ROOT / HERMES / "LICENSE").read_text(encoding="utf-8") == (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_hermes_skill_is_the_main_skill_with_flat_metadata():
    """Hermes skips a packaged skill whose metadata is not a flat map of strings; the text must not drift."""
    head, _, body = skill_parts("skills/watchreel/SKILL.md")
    hermes_head, hermes_metadata, hermes_body = skill_parts(f"{HERMES}/skills/watchreel/SKILL.md")
    assert (hermes_head, hermes_body) == (head, body)
    assert hermes_metadata and all(isinstance(k, str) and isinstance(v, str) for k, v in hermes_metadata.items()), hermes_metadata


def test_agent_install_steps_use_the_commands_of_the_readme():
    # An agent follows docs/agent-install.md word for word: its plugin commands must be the ones the README gives.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    steps = (ROOT / "docs/agent-install.md").read_text(encoding="utf-8")
    assert "docs/agent-install.md" in readme
    commands = re.findall(r"^((?:claude|codex|gemini) .+)$", steps, re.MULTILINE)
    assert len(commands) == 5
    assert all(command in readme for command in commands), commands
