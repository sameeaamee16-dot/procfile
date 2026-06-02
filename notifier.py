from __future__ import annotations

from config import CONFIG


def play_trade_entry_sound() -> None:
    if not CONFIG.notifications.backend_sound_enabled:
        return
    try:
        import winsound

        winsound.Beep(880, 160)
        winsound.Beep(1175, 180)
    except Exception:
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass
