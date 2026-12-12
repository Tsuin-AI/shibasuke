"""Developer FOOTPRINT ingestion -> local FootprintKG.

Pulls a developer's real work into the twin's grounding corpus so the
"upper-bound" twin can answer with cited, high-fidelity reasoning:

  * GitHub  (public API, no key required; honours GITHUB_TOKEN for higher
             rate limits): authored+merged PRs, authored issues, recent
             commit messages, and repo READMEs -- the PR/issue BODIES are
             gold because they contain the developer's own reasoning.
  * Web     (Bright Data Web Unlocker): any blog post / StackOverflow /
             personal-site URL, fetched past anti-bot walls as raw HTML,
             reduced to text.

Each item becomes:
  * one or more DOCS  (chunked, with a source URL) for grounded retrieval, and
  * one concise FACT  (distilled one-liner) for the temporal fact graph.

CLI:
  python -m twin.footprint_ingest --dev-id alex --github torvalds \\
      --max-prs 20 --url https://alex.dev/blog/why-token-bucket

Env:
  GITHUB_TOKEN          optional; raises GitHub API rate limits
  BRIGHTDATA_API_KEY    Bright Data Web Unlocker key (for --url fetches)
  BRIGHTDATA_ZONE       Web Unlocker zone name (default: web_unlocker1)
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import httpx

try:
    from twin.footprint_kg import get_kg
except Exception:  # pragma: no cover - allow `python footprint_ingest.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from twin.footprint_kg import get_kg


_GH_API = "https://api.github.com"
_BRIGHT_ENDPOINT = "https://api.brightdata.com/request"
_UA = {"User-Agent": "ai-twin-footprint/1.0", "Accept": "application/vnd.github+json"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _gh_headers() -> dict:
    h = dict(_UA)
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _chunk(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Paragraph-aware chunking into ~`size`-char windows."""
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            # a single giant paragraph -> hard-split with overlap
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap:]
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>", "\n", html)
    html = re.sub(r"(?is)</(p|div|li|h[1-6])>", "\n", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


# --------------------------------------------------------------------------
# GitHub footprint (public API)
# --------------------------------------------------------------------------

def github_footprint(user: str, *, max_prs: int = 20, max_issues: int = 10,
                     max_repos: int = 5, client: httpx.Client | None = None) -> list[dict]:
    """Return footprint items: {source_id, url, title, text, fact}."""
    owns = client is None
    client = client or httpx.Client(timeout=30.0, headers=_gh_headers())
    items: list[dict] = []
    try:
        # 1) authored PRs (the developer's reasoning lives in PR bodies)
        r = client.get(f"{_GH_API}/search/issues",
                       params={"q": f"author:{user} type:pr", "sort": "updated",
                               "per_page": max_prs})
        if r.status_code == 200:
            for it in r.json().get("items", []):
                title, body = it.get("title", ""), (it.get("body") or "").strip()
                url = it.get("html_url", "")
                repo = _repo_from_url(it.get("repository_url", ""))
                num = it.get("number")
                items.append({
                    "source_id": f"pr:{repo}#{num}", "url": url,
                    "title": title, "text": f"{title}\n\n{body}",
                    "fact": f"In {repo} PR #{num}, {user} {title[0].lower()}{title[1:]}"
                            if title else "",
                })
        # 2) authored issues
        r = client.get(f"{_GH_API}/search/issues",
                       params={"q": f"author:{user} type:issue", "sort": "updated",
                               "per_page": max_issues})
        if r.status_code == 200:
            for it in r.json().get("items", []):
                title, body = it.get("title", ""), (it.get("body") or "").strip()
                repo = _repo_from_url(it.get("repository_url", ""))
                num = it.get("number")
                items.append({
                    "source_id": f"issue:{repo}#{num}", "url": it.get("html_url", ""),
                    "title": title, "text": f"{title}\n\n{body}",
                    "fact": f"In {repo} issue #{num}, {user} raised: {title}" if title else "",
                })
        # 3) top repos + READMEs
        r = client.get(f"{_GH_API}/users/{user}/repos",
                       params={"sort": "pushed", "per_page": max_repos})
        if r.status_code == 200:
            for repo in r.json():
                full = repo.get("full_name", "")
                desc = repo.get("description") or ""
                rd = client.get(f"{_GH_API}/repos/{full}/readme",
                                headers={**_gh_headers(), "Accept": "application/vnd.github.raw"})
                readme = rd.text if rd.status_code == 200 else ""
                items.append({
                    "source_id": f"repo:{full}", "url": repo.get("html_url", ""),
                    "title": full, "text": f"{full}: {desc}\n\n{readme[:4000]}",
                    "fact": f"{user} maintains {full}: {desc}" if desc else "",
                })
        return items
    finally:
        if owns:
            client.close()


def _repo_from_url(repo_api_url: str) -> str:
    # https://api.github.com/repos/OWNER/NAME -> OWNER/NAME
    m = re.search(r"/repos/([^/]+/[^/]+)$", repo_api_url or "")
    return m.group(1) if m else "repo"


def repo_footprint(full: str, *, max_prs: int = 30, max_issues: int = 20,
                   dev: str | None = None, client: httpx.Client | None = None) -> list[dict]:
    """Ground the twin in a whole TARGET REPOSITORY (e.g. the codebase the
    departed developer owned): its README plus recent PRs and issues.

    `full` is "owner/name". When `dev` is given, that developer's own PRs/
    issues are labelled as theirs in the distilled fact; others are recorded
    as repo context so the twin can reason about the codebase as a whole."""
    owns = client is None
    client = client or httpx.Client(timeout=30.0, headers=_gh_headers())
    items: list[dict] = []
    try:
        # README — the codebase overview
        rd = client.get(f"{_GH_API}/repos/{full}/readme",
                        headers={**_gh_headers(), "Accept": "application/vnd.github.raw"})
        if rd.status_code == 200 and rd.text.strip():
            items.append({"source_id": f"repo:{full}",
                          "url": f"https://github.com/{full}",
                          "title": f"{full} README", "text": rd.text[:6000],
                          "fact": f"{full} is the target repository the twin is grounded in."})
        # PRs (merged/closed carry the most reasoning)
        r = client.get(f"{_GH_API}/repos/{full}/pulls",
                       params={"state": "all", "sort": "updated", "direction": "desc",
                               "per_page": max_prs})
        if r.status_code == 200:
            for it in r.json():
                title, body = it.get("title", ""), (it.get("body") or "").strip()
                num, author = it.get("number"), (it.get("user") or {}).get("login", "")
                who = f"{author}" if author else "someone"
                mine = dev and author and author.lower() == dev.lower()
                items.append({
                    "source_id": f"pr:{full}#{num}", "url": it.get("html_url", ""),
                    "title": title, "text": f"PR #{num} by {who}: {title}\n\n{body}",
                    "fact": (f"In {full} PR #{num}, {who} {title[0].lower()}{title[1:]}"
                             if title else ""),
                    "_mine": bool(mine),
                })
        # issues (exclude PRs, which the issues endpoint also returns)
        r = client.get(f"{_GH_API}/repos/{full}/issues",
                       params={"state": "all", "sort": "updated", "direction": "desc",
                               "per_page": max_issues})
        if r.status_code == 200:
            for it in r.json():
                if "pull_request" in it:
                    continue
                title, body = it.get("title", ""), (it.get("body") or "").strip()
                num, author = it.get("number"), (it.get("user") or {}).get("login", "")
                items.append({
                    "source_id": f"issue:{full}#{num}", "url": it.get("html_url", ""),
                    "title": title, "text": f"Issue #{num} by {author}: {title}\n\n{body}",
                    "fact": f"In {full} issue #{num}: {title}" if title else "",
                })
        return items
    finally:
        if owns:
            client.close()


# --------------------------------------------------------------------------
# Web footprint (Bright Data Web Unlocker)
# --------------------------------------------------------------------------

def bright_fetch(url: str, *, timeout: float = 60.0) -> str:
    """Fetch `url` as raw HTML through Bright Data Web Unlocker.

    Returns "" (and prints a hint) if the Bright Data integration is OFF
    (default), BRIGHTDATA_API_KEY is unset, or the request fails -- ingestion of
    other sources must not be blocked."""
    # Paid integration, OFF by default (limited credits). Enable with
    # TWIN_ENABLE_BRIGHTDATA=1 (or TWIN_ENABLE_PAID_APIS=1) plus the key.
    from capture import config as _cfg
    if not _cfg.integration_enabled("brightdata"):
        print("[footprint_ingest] Bright Data integration OFF (default); "
              "set TWIN_ENABLE_BRIGHTDATA=1 to enable. Skipping web fetch:", url)
        return ""
    key = os.environ.get("BRIGHTDATA_API_KEY")
    if not key:
        print("[footprint_ingest] BRIGHTDATA_API_KEY unset; skipping web fetch:", url)
        return ""
    zone = os.environ.get("BRIGHTDATA_ZONE", "web_unlocker1")
    try:
        r = httpx.post(_BRIGHT_ENDPOINT, timeout=timeout,
                       headers={"Authorization": f"Bearer {key}",
                                "Content-Type": "application/json"},
                       json={"zone": zone, "url": url, "format": "raw"})
        if r.status_code == 200:
            return r.text
        print(f"[footprint_ingest] Bright Data {r.status_code} for {url}: {r.text[:200]}")
    except Exception as exc:  # noqa: BLE001
        print(f"[footprint_ingest] Bright Data error for {url}: {type(exc).__name__}")
    return ""


def web_footprint(urls: list[str]) -> list[dict]:
    items = []
    for url in urls:
        html = bright_fetch(url)
        if not html:
            continue
        text = _html_to_text(html)
        if len(text) < 80:
            continue
        title = text.split("\n", 1)[0][:120]
        items.append({"source_id": url, "url": url, "title": title,
                      "text": text, "fact": ""})
    return items


# --------------------------------------------------------------------------
# ingest orchestration
# --------------------------------------------------------------------------

def ingest_items(dev_id: str, items: list[dict]) -> dict:
    """Chunk items into docs + distilled facts and write to the KG."""
    kg = get_kg()
    docs, facts = [], 0
    for it in items:
        for ch in _chunk(it.get("text", "")):
            docs.append({"source_id": it["source_id"], "url": it.get("url"),
                         "title": it.get("title"), "chunk": ch})
        fact = (it.get("fact") or "").strip()
        if fact:
            kg.add_fact(dev_id, fact, source=it.get("url") or it["source_id"])
            facts += 1
    ndocs = kg.add_docs(dev_id, docs) if docs else 0
    return {"items": len(items), "docs": ndocs, "facts": facts, **kg.counts(dev_id)}


def ingest(dev_id: str, *, github: str | None = None, repo: str | None = None,
           urls: list[str] | None = None, max_prs: int = 20, max_issues: int = 10,
           max_repos: int = 5) -> dict:
    items: list[dict] = []
    if github:
        items += github_footprint(github, max_prs=max_prs, max_issues=max_issues,
                                  max_repos=max_repos)
    if repo:
        items += repo_footprint(repo, max_prs=max(max_prs, 30),
                                max_issues=max(max_issues, 20), dev=github)
    if urls:
        items += web_footprint(urls)
    return ingest_items(dev_id, items)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest a developer's footprint into the twin KG.")
    ap.add_argument("--dev-id", required=True)
    ap.add_argument("--github", help="GitHub username")
    ap.add_argument("--repo", help="target repository owner/name (e.g. demo-org/demo-repo)")
    ap.add_argument("--url", action="append", default=[], help="web URL (repeatable)")
    ap.add_argument("--max-prs", type=int, default=20)
    ap.add_argument("--max-issues", type=int, default=10)
    ap.add_argument("--max-repos", type=int, default=5)
    a = ap.parse_args(argv)
    stats = ingest(a.dev_id, github=a.github, repo=a.repo, urls=a.url, max_prs=a.max_prs,
                   max_issues=a.max_issues, max_repos=a.max_repos)
    print("ingest complete:", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
