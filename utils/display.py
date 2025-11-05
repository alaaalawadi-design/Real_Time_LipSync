from sys import stdout

from arabic_reshaper import reshape
from bidi.algorithm import get_display

from .constants import CONSOLE_CLEAR_STR, ARABIC_REGEX


def rtl(s: str) -> str:
    """Converts a string from ltr to rtl (for arabic text)"""
    if ARABIC_REGEX.search(s):
        return get_display(reshape(s))  # pyright: ignore[reportReturnType]
    return s


def update_console(msg: str):
    return
    stdout.write(CONSOLE_CLEAR_STR + msg)
    stdout.flush()


def clear_console_line():
    stdout.write(CONSOLE_CLEAR_STR)
    stdout.flush()
