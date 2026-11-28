"""Generate private application credentials without storing the password."""

from argparse import ArgumentParser
from getpass import getpass
import os
from pathlib import Path
from secrets import token_urlsafe
import sys

from werkzeug.security import generate_password_hash


def credentials(password: str, enable_api: bool = False) -> str:
    return (
        f"APP_SECRET_KEY={token_urlsafe(48)}\n"
        "AUTH_USERNAME=admin\n"
        f"AUTH_PASSWORD_HASH='{generate_password_hash(password)}'\n"
        + (f"API_TOKEN={token_urlsafe(48)}\n" if enable_api else "")
    )


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--print-env", action="store_true", help="Print configuration instead of writing .env (for Docker setup)")
    parser.add_argument("--enable-api", action="store_true", help="Include a generated REST API token")
    args = parser.parse_args()
    path = Path(__file__).with_name(".env")
    if not args.print_env and path.exists():
        parser.error(f"{path} already exists; refusing to overwrite it")
    try:
        password = getpass("New admin password: ")
        if not password:
            parser.error("Password cannot be blank")
        if password != getpass("Confirm password: "):
            parser.error("Passwords did not match")
        contents = credentials(password, args.enable_api)
        if args.print_env:
            sys.stdout.write(contents)
        else:
            with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
                output.write(contents)
            print("Wrote .env. Log in as admin.")
    except (EOFError, KeyboardInterrupt):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
