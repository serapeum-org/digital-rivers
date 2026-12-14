"""Contract tests for how this distribution is packaged and released.

These assert on metadata and on the release workflows themselves rather than on
any raster behaviour, so they belong at the root of the test tree next to
`test_deprecated_paths.py` and `test_osgeo_import_contract.py`.

The workflow assertions are deliberately assertions and not a test suite for
GitHub Actions: they pin the handful of properties whose loss is silent and
expensive -- a release cut on `main`, a lockfile commit pushed after the tag, a
draft that publishes to PyPI anyway, a consumer that checks out pre-bump `main`.
`.github/workflows/github-release.yml` carries the reasoning for each.
"""

from __future__ import annotations

import re
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

import digitalrivers

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _workflow(name: str) -> dict:
    """Parse a workflow file into a dict.

    Args:
        name: File name under `.github/workflows`, e.g. `github-release.yml`.

    Returns:
        The parsed YAML mapping.
    """
    path = WORKFLOWS / name
    assert path.exists(), f"missing workflow: {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _text(name: str) -> str:
    """Read a workflow's raw text.

    Args:
        name: File name under `.github/workflows`.

    Returns:
        The file's contents.
    """
    return (WORKFLOWS / name).read_text(encoding="utf-8")


class TestDistributionMetadata:
    """Metadata the distribution must report once installed."""

    def test_version_resolves_from_the_distribution_name(self):
        """Test `__version__` reports the installed version, not `"unknown"`.

        Test scenario:
            The module is named `digitalrivers` but the distribution is
            `digital-rivers`, so resolving the version from `__name__` raises
            `PackageNotFoundError` and silently falls back to `"unknown"` --
            which the release pipeline's wheel job asserts against.
        """
        assert digitalrivers.__version__ != "unknown", (
            "__version__ fell back to 'unknown': it must resolve against the "
            "distribution name 'digital-rivers', not the module name"
        )
        assert digitalrivers.__version__ == version("digital-rivers")


class TestGithubReleasePipeline:
    """Release-pipeline properties whose loss would be silent."""

    def test_the_four_pipeline_jobs_are_present(self):
        """Test github-release runs the prepare/test/release/cleanup pipeline.

        Test scenario:
            Collapsing it back to a single `release` job is what removes the
            branch resolution, the wheel gate and the failure cleanup at once.
        """
        jobs = _workflow("github-release.yml")["jobs"]
        assert set(jobs) == {
            "prepare",
            "pure-wheel-test",
            "release",
            "cleanup-on-failure",
        }, f"unexpected job set: {sorted(jobs)}"
        assert jobs["release"]["needs"] == ["prepare", "pure-wheel-test"]

    def test_the_release_branch_input_does_not_default_to_main(self):
        """Test the dispatch input no longer defaults to `main`.

        Test scenario:
            With `default: "main"` the bump and the tag are pushed straight to
            `main`; on a protected branch that push is rejected after the tag
            already exists.
        """
        workflow = _workflow("github-release.yml")
        # `on` parses as the boolean True in YAML 1.1, which is what PyYAML
        # implements; GitHub reads it as the string key.
        triggers = workflow[True] if True in workflow else workflow["on"]
        assert (
            triggers["workflow_dispatch"]["inputs"]["release-branch"]["default"] == ""
        )

    def test_main_is_rejected_as_a_release_branch(self):
        """Test `prepare` refuses to cut a release on `main`."""
        prepare = _workflow("github-release.yml")["jobs"]["prepare"]
        resolve = next(s for s in prepare["steps"] if s.get("id") == "resolve")
        assert 'GIVEN_BRANCH="${GIVEN_BRANCH#refs/heads/}"' in resolve["run"], (
            "a fully-qualified refs/heads/main must be normalised before the "
            "main check, or it slips past"
        )
        assert '"$GIVEN_BRANCH" = "main"' in resolve["run"]

    def test_the_lockfile_is_not_committed_after_the_tag(self):
        """Test the manual `pixi lock` + commit steps are gone.

        Test scenario:
            The pinned shared action already folds the refreshed lockfile into
            the version-bump commit and moves the tag, and refuses to amend on
            its `cz bump --files-only` recovery path. The manual steps had no
            such guard, so on that path they pushed a commit AFTER the tag and
            the tag described a tree one commit behind what gets published.
        """
        text = _text("github-release.yml")
        assert not re.search(r"^\s*run:\s*pixi lock\s*$", text, re.MULTILINE)
        assert "git add pixi.lock" not in text
        assert "sync pixi.lock after version bump" not in text

    def test_the_bump_and_tag_are_verified(self):
        """Test the release job asserts the tag landed on HEAD."""
        steps = _workflow("github-release.yml")["jobs"]["release"]["steps"]
        verify = next(s for s in steps if "Verify the bump commit" in s.get("name", ""))
        assert "git tag --points-at HEAD" in verify["run"], (
            "`git describe --exact-match` returns one arbitrary tag when several "
            "point at HEAD; --points-at is the check that holds"
        )

    def test_a_draft_withholds_the_release_ref(self):
        """Test the draft guard tests both the boolean and the string form.

        Test scenario:
            `draft` only hides the Release page -- the bump and tag are already
            pushed and the job still concludes success, so a consumer gated on
            that success would publish to PyPI irreversibly. Withholding the
            artifact is the signal, and `github.event.inputs.*` delivers a
            boolean input as a string.
        """
        steps = _workflow("github-release.yml")["jobs"]["release"]["steps"]
        guarded = [s for s in steps if "release-ref" in str(s).lower()]
        assert guarded, "no release-ref steps found"
        for step in guarded:
            condition = str(step.get("if", ""))
            assert "inputs.draft != true" in condition, step.get("name")
            assert "inputs.draft != 'true'" in condition, step.get("name")

    def test_expressions_reach_the_shell_through_env(self):
        """Test no `${{ }}` expression is interpolated into a `run:` body.

        Test scenario:
            GitHub expands an expression into the script before bash parses it,
            so an interpolated value is read as shell source rather than as
            data. Every expression must arrive via `env:`.
        """
        offenders = []
        audited = (
            "github-release.yml",
            "pypi-release.yml",
            # The one release workflow holding ACTIONS_DEPLOY_TOKEN, and so the one that least
            # tolerates an interpolated value being read as shell source. tests.yml is
            # deliberately absent: it interpolates ${{ matrix.environment }} into `run:` by design.
            "github-pages-mkdocs.yml",
            "pure-wheel-test.yml",
        )
        for name in audited:
            for job in _workflow(name)["jobs"].values():
                for step in job.get("steps", []) or []:
                    if "${{" in str(step.get("run", "")):
                        offenders.append(f"{name}: {step.get('name', step.get('run'))}")
        assert not offenders, f"expressions interpolated into run bodies: {offenders}"

    def test_cleanup_only_deletes_a_branch_this_run_created(self):
        """Test the cleanup job is gated on ownership and on cancellation."""
        job = _workflow("github-release.yml")["jobs"]["cleanup-on-failure"]
        condition = str(job["if"])
        assert "cancelled()" in condition, (
            "failure() alone is false for a cancelled run, which leaves the "
            "branch behind on every cancel"
        )
        assert "needs.prepare.outputs.created == 'true'" in condition


class TestReleaseRefHandoff:
    """The release-ref contract between github-release and its consumers."""

    @pytest.mark.parametrize(
        "name, job",
        [
            ("pypi-release.yml", "build"),
            ("github-pages-mkdocs.yml", "deploy-release"),
        ],
    )
    def test_the_consumer_resolves_the_recorded_commit(self, name, job):
        """Test each consumer checks out the release-ref SHA, not head_sha.

        Test scenario:
            On the `workflow_run` path, `head_branch` / `head_sha` point at the
            dispatched ref -- pre-bump `main` -- not at the commit carrying the
            version bump. Checking that out publishes the previous version.

        Args:
            name: The consumer workflow's file name.
            job: The job within it that performs the release action.
        """
        steps = _workflow(name)["jobs"][job]["steps"]
        resolve = next(s for s in steps if s.get("id") == "ref")
        assert "release-ref.txt" in resolve["run"]
        assert '[ "${#REF}" -eq 40 ]' in resolve["run"], (
            "a blank ref is trimmed away by actions/checkout, which then "
            "resolves the default branch; the shape check is what refuses it"
        )
        checkouts = [s for s in steps if "actions/checkout" in str(s.get("uses", ""))]
        assert checkouts, f"{name}:{job} has no checkout"
        assert any(
            "steps.ref.outputs.ref" in str(s.get("with", {}).get("ref", ""))
            for s in checkouts
        ), f"{name}:{job} does not check out the resolved ref"

    @pytest.mark.parametrize(
        "name, job",
        [
            ("pypi-release.yml", "build"),
            ("github-pages-mkdocs.yml", "deploy-release"),
        ],
    )
    def test_the_consumer_is_fork_guarded(self, name, job):
        """Test a workflow_run from a fork can never reach the secrets.

        Args:
            name: The consumer workflow's file name.
            job: The job within it that performs the release action.
        """
        condition = str(_workflow(name)["jobs"][job]["if"])
        assert "github.event.workflow_run.head_repository.fork == false" in condition
        assert "github.event.workflow_run.conclusion == 'success'" in condition

    def test_the_publishing_job_performs_no_checkout(self):
        """Test the job holding `PYPI_PUBLISH` checks nothing out.

        Test scenario:
            A `workflow_run` workflow runs with the repository's secrets available, so a job that both
            holds the publish credential and checks out a ref reaching it from the triggering run is a
            path from "can push a branch" to "can publish to PyPI" -- SonarCloud `githubactions:S7631`
            and CodeQL `actions/untrusted-checkout/high`. The `build` job checks the tree out and holds
            no credential; the `publish` job holds the credential and checks nothing out. Collapsing
            them back into one job is what this pins.
        """
        jobs = _workflow("pypi-release.yml")["jobs"]
        holders = [n for n, job in jobs.items() if "secrets.PYPI_PUBLISH" in str(job)]
        assert holders == ["publish"], f"PYPI_PUBLISH reachable from {holders}"
        for name in holders:
            steps = jobs[name].get("steps", []) or []
            checkouts = [
                st for st in steps if "actions/checkout" in str(st.get("uses", ""))
            ]
            assert not checkouts, f"{name} holds PYPI_PUBLISH and checks out code"

        # And the converse: the job that does check out must not be able to publish.
        build_steps = jobs["build"].get("steps", []) or []
        assert any(
            "actions/checkout" in str(st.get("uses", "")) for st in build_steps
        ), "the build job no longer checks out the released commit"
        assert "secrets.PYPI_PUBLISH" not in str(jobs["build"])


class TestChangelogGeneration:
    """The change log is commitizen's output, produced by `cz bump` during a release."""

    def test_cz_bump_writes_the_changelog(self):
        """Test commitizen is configured to roll the change log over on bump.

        Test scenario:
            With `update_changelog_on_bump = false`, `cz bump` moves the version and cuts the
            tag but never touches `changelog_file` -- so no `## <version>` section is ever
            written. The release action then cannot find one and falls back to a bare
            "Release <version>" body (`actions/release/github` "Extract release notes from
            changelog"), which is why every release after 0.1.0 shipped with empty notes.
        """
        config = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        block = config.split("[tool.commitizen]", 1)[1].split("\n[", 1)[0]
        assert "update_changelog_on_bump = true" in block, (
            "cz bump must write the change log; with it false the release notes fall back "
            "to a bare 'Release <version>' body"
        )

    def test_the_changelog_file_commitizen_writes_exists(self):
        """Test `changelog_file` names a file that is actually present.

        Test scenario:
            The release action hard-errors when the configured change log is missing, before
            it reaches the bump.
        """
        config = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        block = config.split("[tool.commitizen]", 1)[1].split("\n[", 1)[0]
        declared = [ln for ln in block.splitlines() if ln.strip().startswith("changelog_file")]
        assert declared, "[tool.commitizen] declares no changelog_file"
        name = declared[0].split("=", 1)[1].strip().strip('"').strip("'")
        assert (REPO_ROOT / name).exists(), f"changelog_file points at a missing path: {name}"
