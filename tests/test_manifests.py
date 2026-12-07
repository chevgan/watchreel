"""Release manifests agree with the package, so a release publishes one version everywhere."""

import json
import re
from importlib.metadata import version
from pathlib import Path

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
    }
    assert versions == dict.fromkeys(versions, version("watchreel"))


def test_pypi_readme_images_point_at_this_release_tag():
    # PyPI cannot show README images by relative path; pyproject.toml rewrites them to the release tag.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    urls = re.findall(r"https://raw\.githubusercontent\.com/chevgan/watchreel/([^/]+)/assets/", pyproject)
    assert urls == [f"v{version('watchreel')}"]
    paths = re.findall(r'(?:src|srcset)="([^"]+)"', (ROOT / "README.md").read_text(encoding="utf-8"))
    assert paths and all(p.startswith("assets/") for p in paths)  # GitHub shows them from the repository


DOCS = ["README.md", "docs/reference.md", "docs/video-to-skill.md", "bench/README.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md"]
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
