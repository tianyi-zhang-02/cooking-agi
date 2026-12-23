"""The note catalogue's topics (topics.toml): which topic each note belongs to, and each topic's notes
in reading order, grouped under the sections they come from.

The sidebar, the topic pages, search results and the breadcrumb above each title all use this; a
note's file and URL never move. Site pages (home, tracks, self-check, guides) belong to no topic.
"""
import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = tomllib.loads((HERE / "topics.toml").read_text(encoding="utf-8"))
TOPICS = DATA["topic"]
BY_ID = {topic["id"]: topic for topic in TOPICS}
SITE_PAGES = set(DATA.get("site_pages", []))
SITE_FOLDERS = tuple(folder.rstrip("/") + "/" for folder in DATA.get("site_folders", []))


def missing_short_names(topics: list) -> list:
    """Every topic's sidebar row shows its short name, so each language needs one: what is missing."""
    return [f'{topic.get("id", "?")}: {key}' for topic in topics for key in ("short_zh", "short_en")
            if not isinstance(topic.get(key), str) or not topic[key].strip()]


if missing_short_names(TOPICS):
    raise ValueError("site/topics.toml: each topic needs a short name: " + ", ".join(missing_short_names(TOPICS)))

# depth.toml: each deep dive (深入) under the core note (基础) it extends; every other note in a topic is core
DEPTH = tomllib.loads((HERE / "depth.toml").read_text(encoding="utf-8")) if (HERE / "depth.toml").exists() else {}
_PARENT = {child: parent for parent, entry in DEPTH.items() for child in entry.get("deep", [])}

_EXACT = {note: topic["id"] for topic in TOPICS for note in topic.get("notes", [])}
_FOLDERS = sorted(((folder.rstrip("/") + "/", topic["id"]) for topic in TOPICS for folder in topic.get("folders", [])),
                  key=lambda item: len(item[0]), reverse=True)


def parent_of(note: str):
    """The core note a deep dive extends, or None for a core note."""
    return _PARENT.get(note)


def deep_of(note: str) -> list:
    """A core note's deep dives, in the order depth.toml lists them."""
    return list(DEPTH.get(note, {}).get("deep", []))


def _core_first(pairs: list, source) -> list:
    """A group's notes with each deep dive right after its core note (and that note's earlier deep dives)."""
    keys = [source(pair["zh"]) for pair in pairs]
    by_key = dict(zip(keys, pairs))
    out = []
    for key in keys:
        if parent_of(key) in by_key:
            continue                      # placed after its parent below
        out.append(by_key[key])
        out.extend(by_key[child] for child in deep_of(key) if child in by_key)
    return out


def is_site_page(note: str) -> bool:
    return note in SITE_PAGES or note.startswith(SITE_FOLDERS)


def topic_of(note: str):
    """The topic id a note (its Chinese source path, e.g. "00-foundations/core/bert.md") belongs to,
    or None for a site page or a note no rule covers."""
    if is_site_page(note):
        return None
    if note in _EXACT:
        return _EXACT[note]
    return next((topic for folder, topic in _FOLDERS if note.startswith(folder)), None)


def group_name(section: dict, lang: str) -> str:
    """A section's name as a group heading inside a topic ("03 · 注意力" -> "注意力")."""
    return re.sub(r"^\d+\s*·\s*", "", section.get(lang) or section.get("zh", ""))


def _in_group(group: dict, note: str) -> bool:
    return note in group.get("notes", []) or any(note.startswith(f.rstrip("/") + "/") for f in group.get("folders", []))


def tree(sections: list, source) -> list:
    """Each topic with its groups in the site's reading order:
    [{**topic, "groups": [{"zh", "en", "line_zh", "line_en", "pairs": [{"zh": Page, "en": Page|None}]}], "count": n}].
    `source(page)` gives a page's note key. The groups topics.toml names come first, their notes in the
    order the group lists them (then the rest of its folders in section order), each deep dive right after the
    core note it extends (depth.toml); the rest of a topic's notes are grouped by the section they come from."""
    out = {}
    for topic in TOPICS:
        named = [{"zh": g["zh"], "en": g["en"], "line_zh": g.get("line_zh", ""), "line_en": g.get("line_en", ""),
                  "pairs": [], "rule": g} for g in topic.get("group", [])]
        out[topic["id"]] = dict(topic, groups=named, count=0, _by_section={})
    for section in sections:
        for pair in section["pages"]:
            note = source(pair["zh"])
            topic = topic_of(note)
            if not topic:
                continue
            entry = out[topic]
            entry["count"] += 1
            group = next((g for g in entry["groups"] if "rule" in g and _in_group(g["rule"], note)), None)
            if group is None:
                key = id(section)
                if key not in entry["_by_section"]:
                    entry["_by_section"][key] = {"zh": group_name(section, "zh"), "en": group_name(section, "en"),
                                                 "line_zh": "", "line_en": "", "pairs": []}
                    entry["groups"].append(entry["_by_section"][key])
                group = entry["_by_section"][key]
            group["pairs"].append(pair)
    result = []
    for topic in TOPICS:
        entry = out[topic["id"]]
        # named groups first, then any section group
        rank = lambda g: 0 if "rule" in g else 1
        for group in entry["groups"]:
            if "rule" in group:   # a group's listed notes first, in the order listed
                listed = {note: i for i, note in enumerate(group["rule"].get("notes", []))}
                group["pairs"].sort(key=lambda pair: listed.get(source(pair["zh"]), len(listed)))
            group["pairs"] = _core_first(group["pairs"], source)
        ordered = sorted((g for g in entry["groups"] if g["pairs"]), key=rank)
        entry["groups"] = [{k: v for k, v in g.items() if k != "rule"} for g in ordered]
        entry.pop("_by_section")
        result.append(entry)
    return result


def unassigned(sections: list, source) -> list:
    """Notes neither in a topic nor a site page: should always be empty (a test checks)."""
    return [source(pair["zh"]) for section in sections for pair in section["pages"]
            if topic_of(source(pair["zh"])) is None and not is_site_page(source(pair["zh"]))]
