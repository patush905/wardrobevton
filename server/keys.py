"""
Every storage path in one place. Pure functions, no dependencies.

The users/{user_id}/ prefix on everything keeps one user's files together.
"""


def avatar(user_id: str, avatar_id: str) -> str:
    return f"users/{user_id}/avatars/{avatar_id}.jpg"


def garment(user_id: str, garment_id: str) -> str:
    return f"users/{user_id}/garments/{garment_id}.jpg"


def tryon_result(user_id: str, tryon_id: str) -> str:
    return f"users/{user_id}/tryons/{tryon_id}/result.png"


def tryon_mask(user_id: str, tryon_id: str) -> str:
    return f"users/{user_id}/tryons/{tryon_id}/mask.png"


def tryon_keep(user_id: str, tryon_id: str) -> str:
    return f"users/{user_id}/tryons/{tryon_id}/keep.png"


def tryon_files(user_id: str, tryon_id: str) -> list[str]:
    """Everything a try-on may have stored (not all of them need exist)."""
    return [tryon_result(user_id, tryon_id), tryon_mask(user_id, tryon_id),
            tryon_keep(user_id, tryon_id)]
