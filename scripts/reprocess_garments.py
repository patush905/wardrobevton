"""
Re-run background removal on garments that were added with their original
background (before the cut-out feature existed, or when "Original" was picked).

    PYTHONPATH=. python scripts/reprocess_garments.py --user <user id>            # dry run: lists what would change
    PYTHONPATH=. python scripts/reprocess_garments.py --user <user id> --apply    # replaces the stored images

For each of the user's garments it runs server.cutout.cutout() on the stored
image. A garment is only replaced when a cut-out is offered (the same sanity
checks as the add-garment dialog) AND --apply is given. The new image
overwrites the old one at the same storage path, so there is no undo: look at
the dry run first, and use --only <garment id> (repeatable) to limit it.

Uses whatever server.deps points at (Supabase when SUPABASE_URL is set, else an
empty in-memory store), so run it with the same environment as the server.
"""

import argparse
import asyncio

from server import cutout
from server.deps import get_repo, get_storage


async def reprocess(user_id: str, apply: bool = False, only: list[str] | None = None, repo=None, storage=None) -> dict:
    repo = repo or get_repo()
    storage = storage or get_storage()
    result = {"replaced": [], "skipped": [], "would_replace": []}
    for g in await repo.garments(user_id):
        if only and g["id"] not in only:
            continue
        original = await storage.download(g["storage_path"])
        out, why, _evened, _checks = await asyncio.to_thread(cutout.cutout, original)
        if out is None:
            result["skipped"].append((g["id"], g["name"], why))
            continue
        if apply:
            await storage.upload(g["storage_path"], out)
            result["replaced"].append((g["id"], g["name"]))
        else:
            result["would_replace"].append((g["id"], g["name"]))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="user id whose garments to process")
    ap.add_argument("--apply", action="store_true", help="actually replace the stored images (default: dry run)")
    ap.add_argument("--only", action="append", help="only this garment id (repeatable)")
    args = ap.parse_args()
    res = asyncio.run(reprocess(args.user, args.apply, args.only))
    for key, rows in res.items():
        for row in rows:
            print(key, *row)
    if not args.apply and res["would_replace"]:
        print("Dry run. Re-run with --apply to replace these images.")


if __name__ == "__main__":
    main()
