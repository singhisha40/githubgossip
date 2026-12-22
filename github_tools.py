"""Issues, PRs aur commits: sawaal aane par hi GitHub API se laate hain."""
import requests
from langchain_core.tools import tool

API = "https://api.github.com"


def clip(text, limit):
    text = text or ""
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def make_github_tools(repo: str, sources: dict):
    """sources dict mein har use hua link jama hota hai (UI mein dikhane ke liye)."""

    def get(path, **params):
        resp = requests.get(f"{API}{path}", params=params, timeout=30,
                            headers={"Accept": "application/vnd.github+json"})
        if resp.status_code in (403, 429) and "rate limit" in resp.text.lower():
            raise RuntimeError("GitHub API rate limit reached (no token). Try again later.")
        resp.raise_for_status()
        return resp.json()

    def cite(label, url):
        number = sources.setdefault(url, (len(sources) + 1, label))[0]
        return f"[{number}]"

    def safe(action):
        try:
            return action()
        except Exception as error:
            return f"GitHub request failed: {error}"

    @tool
    def search_issues_and_prs(keywords: str = "", kind: str = "issue", state: str = "all") -> str:
        """Search this repo's issues or pull requests, newest first.
        kind: 'issue' or 'pr'. state: 'open', 'closed' or 'all'.
        keywords: a few words, or empty to list the latest ones."""
        def run():
            query = f"repo:{repo} is:{'pr' if kind == 'pr' else 'issue'} {keywords}"
            if state in ("open", "closed"):
                query += f" state:{state}"
            data = get("/search/issues", q=query, sort="created", order="desc", per_page=8)
            lines = [f"Total matches: {data['total_count']}"]
            for item in data["items"]:
                ref = cite(f"#{item['number']} {item['title']}", item["html_url"])
                lines.append(f"{ref} #{item['number']} [{item['state']}] {item['title']} "
                             f"(created {item['created_at'][:10]})\n{clip(item['body'], 300)}")
            return "\n\n".join(lines)
        return safe(run)

    @tool
    def get_issue_or_pr(number: int) -> str:
        """Read one issue or pull request with its first comments."""
        def run():
            item = get(f"/repos/{repo}/issues/{int(number)}")
            ref = cite(f"#{item['number']} {item['title']}", item["html_url"])
            text = (f"{ref} #{item['number']} [{item['state']}] {item['title']}\n"
                    f"{clip(item['body'], 4000)}")
            if "pull_request" in item:
                pr = get(f"/repos/{repo}/pulls/{int(number)}")
                text += f"\nMerged: {pr['merged']}, files changed: {pr['changed_files']}"
            if item["comments"]:
                for c in get(f"/repos/{repo}/issues/{int(number)}/comments", per_page=8):
                    text += f"\n\nComment by {c['user']['login']}: {clip(c['body'], 800)}"
            return text
        return safe(run)

    @tool
    def list_commits(path: str = "", limit: int = 10) -> str:
        """List recent commits, optionally only those touching a file or folder path."""
        def run():
            params = {"per_page": max(1, min(int(limit), 30))}
            if path:
                params["path"] = path
            lines = []
            for c in get(f"/repos/{repo}/commits", **params):
                info = c["commit"]
                title = info["message"].split("\n")[0]
                ref = cite(f"commit {c['sha'][:7]} {title}", c["html_url"])
                lines.append(f"{ref} {c['sha'][:7]} {info['author']['date'][:10]} "
                             f"{info['author']['name']}: {title}")
            return "\n".join(lines) or "No commits found."
        return safe(run)

    @tool
    def get_commit(sha: str) -> str:
        """Show one commit's message and file changes."""
        def run():
            c = get(f"/repos/{repo}/commits/{sha}")
            ref = cite(f"commit {c['sha'][:7]}", c["html_url"])
            text = f"{ref} {c['commit']['message']}\n"
            for f in c["files"][:10]:
                text += (f"\n{f['filename']} (+{f['additions']} -{f['deletions']})\n"
                         f"{clip(f.get('patch'), 1200)}")
            return text
        return safe(run)

    return [search_issues_and_prs, get_issue_or_pr, list_commits, get_commit]
