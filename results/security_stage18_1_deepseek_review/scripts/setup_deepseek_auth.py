#!/home/clin/.conda/envs/kv_repro/bin/python
"""Securely prompt for and store the authorized DeepSeek API key."""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path

AUTH_PATH = Path("/home/clin/.config/deepseek/auth.json")


def main():
    AUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(AUTH_PATH.parent, 0o700)
    key = getpass.getpass("DeepSeek API Key (input hidden): ").strip()
    if not key:
        raise SystemExit("No key entered; existing configuration was not changed.")
    if "\n" in key or "\r" in key:
        raise SystemExit("Invalid key: newline detected.")
    payload = {"OPENAI_API_KEY": key}
    temporary = AUTH_PATH.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    os.replace(temporary, AUTH_PATH)
    os.chmod(AUTH_PATH, 0o600)
    print(f"Stored DeepSeek auth at {AUTH_PATH}")
    print("Permissions: 0600. Key was not printed or logged.")


if __name__ == "__main__":
    main()
