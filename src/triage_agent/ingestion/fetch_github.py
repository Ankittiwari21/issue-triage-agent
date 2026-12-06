import os
import re
from pathlib import Path

import httpx
from dotenv import load_dotenv

from triage_agent.schemas import RawDocument

REPO_OWNER = "fastapi"
REPO_NAME = "fastapi"
TARGET_ISSUES = 250
TARGET_DOCS = 40

OUTPUT_PATH = Path("data/raw/corpus.jsonl")


def clean_text(text: str) -> str:
    """Remove HTML comments, MkDocs anchor tags, and excessive blank lines."""
    # Remove HTML comments like <!-- ... -->
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Remove FastAPI MkDocs heading anchors like { #response-model-priority }
    text = re.sub(r"\{\s*#[\w-]+\s*\}", "", text)
    # Normalize Windows line endings and collapse 3+ newlines into 2
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_headers(token: str) -> dict[str, str]:
    """Create authenticated headers for the GitHub REST API."""
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2026-03-10",
    }


def fetch_issues(client: httpx.Client, target_count: int) -> list[RawDocument]:
    """Fetch closed non-PR issues using GitHub Search API (server-side PR filter)."""
    documents: list[RawDocument] = []
    url = "https://api.github.com/search/issues"
    query = f"repo:{REPO_OWNER}/{REPO_NAME} is:issue is:closed"

    for page in range(1, 10):
        if len(documents) >= target_count:
            break

        response = client.get(
            url,
            params={
                "q": query,
                "sort": "updated",
                "order": "desc",
                "per_page": 100,
                "page": page,
            },
        )
        response.raise_for_status()
        items = response.json().get("items", [])

        if not items:
            break

        for item in items:
            raw_body = item.get("body") or ""
            cleaned_body = clean_text(raw_body)
            labels = [lbl["name"] for lbl in item.get("labels", [])]

            if len(cleaned_body) < 80:
                continue

            doc = RawDocument(
                doc_id=f"issue_{item['number']}",
                source_type="issue",
                title=item["title"].strip(),
                body=cleaned_body,
                labels=labels,
                url=item["html_url"],
                created_at=item.get("created_at"),
            )
            documents.append(doc)

            if len(documents) >= target_count:
                break

        print(f"[Issues] Search page {page} -> {len(documents)}/{target_count} collected")

    return documents


def fetch_docs(client: httpx.Client, target_count: int) -> list[RawDocument]:
    """Fetch core FastAPI English tutorial Markdown files."""
    tree_url = (
        f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}"
        "/git/trees/master?recursive=1"
    )
    tree_resp = client.get(tree_url)
    tree_resp.raise_for_status()

    md_paths = [
        entry["path"]
        for entry in tree_resp.json().get("tree", [])
        if entry["type"] == "blob"
        and entry["path"].startswith("docs/en/docs/tutorial/")
        and entry["path"].endswith(".md")
    ][:target_count]

    documents: list[RawDocument] = []
    for path in md_paths:
        raw_url = (
            f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}"
            f"/master/{path}"
        )
        resp = client.get(raw_url)
        resp.raise_for_status()

        cleaned_body = clean_text(resp.text)
        if len(cleaned_body) < 100:
            continue

        # Extract the first '# Heading' as the title, or fall back to filename
        title_match = re.search(r"^#\s+(.+)$", cleaned_body, flags=re.MULTILINE)
        title = title_match.group(1).strip() if title_match else Path(path).stem

        slug = path.removeprefix("docs/en/docs/").removesuffix(".md").replace("/", "_")
        doc = RawDocument(
            doc_id=f"doc_{slug}",
            source_type="doc",
            title=title,
            body=cleaned_body,
            labels=["documentation", "tutorial"],
            url=f"https://github.com/{REPO_OWNER}/{REPO_NAME}/blob/master/{path}",
            created_at=None,
        )
        documents.append(doc)

    print(f"[Docs] Collected {len(documents)} Markdown documentation files")
    return documents


def save_jsonl(documents: list[RawDocument], output_path: Path) -> None:
    """Write validated Pydantic models to a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(doc.model_dump_json() + "\n")


def main() -> None:
    load_dotenv()
    token = os.getenv("GITHUB_TOKEN")
    if not token or token == "your_github_personal_access_token_here":
        raise RuntimeError(
            "Missing valid GITHUB_TOKEN in .env. Please add your GitHub token first."
        )

    headers = build_headers(token)
    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        issues = fetch_issues(client, TARGET_ISSUES)
        docs = fetch_docs(client, TARGET_DOCS)

    all_docs = issues + docs
    save_jsonl(all_docs, OUTPUT_PATH)
    print(f"\nDone! Saved {len(all_docs)} documents ({len(issues)} issues, {len(docs)} docs) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()