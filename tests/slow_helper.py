"""Importable (by spawned workers) stand-ins for a hanging grader."""

import time


def hang(*_args, **_kwargs):
    time.sleep(60)
    return {}
