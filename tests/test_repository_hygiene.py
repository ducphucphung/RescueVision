import re
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_FILE_SUFFIXES = {".ipynb", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}
EXCLUDED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "artifacts",
    "env",
    "venv",
}
USER_SPECIFIC_PATH = re.compile(
    r"(?:/(?:home|Users)/[A-Za-z0-9._-]+/|[A-Za-z]:[\\/]Users[\\/][^\\/]+[\\/])",
    re.IGNORECASE,
)


class RepositoryHygieneTests(unittest.TestCase):
    def test_repository_has_no_user_specific_absolute_paths(self):
        matches = []

        for path in PROJECT_ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_FILE_SUFFIXES:
                continue
            if any(part in EXCLUDED_DIRECTORIES for part in path.relative_to(PROJECT_ROOT).parts):
                continue

            content = path.read_text(encoding="utf-8-sig", errors="replace")
            if USER_SPECIFIC_PATH.search(content):
                matches.append(str(path.relative_to(PROJECT_ROOT)))

        self.assertEqual(
            [],
            matches,
            "Replace user-specific absolute paths with CLI arguments or "
            "repository-relative paths in: " + ", ".join(matches),
        )


if __name__ == "__main__":
    unittest.main()
