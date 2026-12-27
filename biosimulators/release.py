"""Render release metadata and submit a validated image to BioSimulators."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import requests

REPOSITORY = "matthiaskoenig/sbmlsim"
IMAGE = "ghcr.io/matthiaskoenig/biosimulators-sbmlsim"
ISSUES = "https://api.github.com/repos/biosimulators/Biosimulators/issues"
LABEL = "Validate/submit simulator"
TEMPLATE = Path(__file__).with_name("biosimulators.json")


def specification(version, digest):
    """Bind the capability template to a single immutable image."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Expected a stable sbmlsim version, got {version!r}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected the SHA-256 digest of the published image")
    spec = json.loads(TEMPLATE.read_text())
    spec["version"] = version
    spec["image"].update(url=f"{IMAGE}:{version}", digest=digest)
    return spec


def asset_url(version):
    """Get the public URL of a versioned specification."""
    return f"https://github.com/{REPOSITORY}/releases/download/{version}/biosimulators.json"


def request(method, url, token=None, **kwargs):
    """Call GitHub with a bounded timeout and require a successful response."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.request(method, url, headers=headers, timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def publish_spec(spec):
    """Never replace metadata already attached to a release."""
    version = spec["version"]
    token = os.environ["GITHUB_TOKEN"]
    release = request(
        "GET",
        f"https://api.github.com/repos/{REPOSITORY}/releases/tags/{version}",
        token,
    )
    if release["draft"] or release["prerelease"]:
        raise ValueError("Expected a published stable release")
    if not any(a["name"] == "biosimulators.json" for a in release["assets"]):
        url = f"https://uploads.github.com/repos/{REPOSITORY}/releases/{release['id']}/assets"
        request("POST", url, token, params={"name": "biosimulators.json"}, json=spec)
    if request("GET", asset_url(version)) != spec:
        raise ValueError("Published specifications differ from this build")


def issue_body(version, commit):
    """Render the YAML block expected by the validation workflow."""
    return f"""---
id: sbmlsim
version: "{version}"
specificationsUrl: {asset_url(version)}
validateImage: true
commitSimulator: {str(commit).lower()}

---"""


def labels(issue):
    """Extract label names from an issue."""
    return {item["name"] for item in issue["labels"]}


def submit(version, commit, token):
    """A validation-only issue can be promoted to a submission by editing it."""
    title = f"Submit sbmlsim {version}"
    body = issue_body(version, commit)
    user = request("GET", "https://api.github.com/user", token)["login"]
    page = 1
    while True:
        issues = request(
            "GET",
            ISSUES,
            token,
            params={
                "state": "all",
                "creator": user,
                "per_page": 100,
                "page": page,
            },
        )
        issue = next(
            (i for i in issues if i["title"] == title and "pull_request" not in i), None
        )
        if issue or len(issues) < 100:
            break
        page += 1
    if issue is None:
        issue = request(
            "POST",
            ISSUES,
            token,
            json={"title": title, "body": body, "labels": [LABEL]},
        )
    elif issue["state"] == "open":
        old_body = issue["body"]
        if not commit and "commitSimulator: true" in old_body:
            raise ValueError("Cannot downgrade an existing submission")
        if not old_body.startswith(body) or labels(issue) & {"Invalid", "Action error"}:
            # An edit triggers validation again. The marker makes retries distinct.
            body += f"\n\n<!-- Retry {time.time_ns()} -->"
            issue = request(
                "PATCH", f"{ISSUES}/{issue['number']}", token, json={"body": body}
            )
    print(issue["html_url"], flush=True)
    if LABEL not in labels(issue):
        raise RuntimeError(
            f"Ask BioSimulators maintainers to apply '{LABEL}' and verify label permissions"
        )
    return issue["number"]


def monitor(number, commit, token, attempts=60):
    """Distinguish validation, pending approval and actual registration."""
    for attempt in range(attempts):
        if attempt:
            time.sleep(30)
        issue = request("GET", f"{ISSUES}/{number}", token)
        status = labels(issue)
        if status & {"Invalid", "Action error"}:
            if attempt == 0:
                continue  # allow the validator to clear labels on a retry
            raise RuntimeError(f"BioSimulators validation failed: {issue['html_url']}")
        if "Validated" in status:
            if not commit:
                print("Validation passed.")
                return
            if issue["state"] == "closed" and "Approved" in status:
                print("BioSimulators accepted the release.")
                return
            if attempt >= 2 and "Approved" not in status:
                print(
                    f"::warning::Validated. Awaiting curator approval at {issue['html_url']}"
                )
                return
        if issue["state"] == "closed":
            raise RuntimeError(f"Issue closed without approval: {issue['html_url']}")
    raise TimeoutError(f"BioSimulators submission still pending: {ISSUES}/{number}")


def main():
    """Render metadata, stage a release or submit it to the registry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["render", "image", "validate", "submit"])
    parser.add_argument("version")
    parser.add_argument("digest")
    args = parser.parse_args()
    spec = specification(args.version, args.digest)
    if args.mode == "render":
        print(json.dumps(spec, indent=2))
        return
    publish_spec(spec)
    if args.mode != "image":
        token = os.environ["BIOSIMULATORS_GITHUB_TOKEN"]
        if not token:
            raise RuntimeError("Configure BIOSIMULATORS_GITHUB_TOKEN before submitting")
        commit = args.mode == "submit"
        number = submit(args.version, commit, token)
        monitor(number, commit, token)


if __name__ == "__main__":
    main()
