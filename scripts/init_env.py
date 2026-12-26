"""Generate private local credentials once. Never overwrite an existing .env."""

import os
import secrets
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    settings = (root / ".env.example").read_text(encoding="utf-8")
    for name in ("POSTGRES_PASSWORD", "API_PASSWORD", "JWT_SECRET"):
        settings = settings.replace(f"{name}=\n", f"{name}={secrets.token_hex(32)}\n")
    try:
        fd = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print("Keeping the existing .env")
        return
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(settings)


if __name__ == "__main__":
    main()
