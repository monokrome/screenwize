"""Hotkey-based labeling system."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Optional

from pynput import keyboard


@dataclass
class LabelConfig:
    """Configuration for a label hotkey."""

    key: str  # e.g., "f1", "f2", "1", "2"
    label: str  # e.g., "boss_fight", "death", "menu"
    description: str = ""


@dataclass
class HotkeyLabeler:
    """Manages hotkey-to-label mappings and callbacks."""

    configs: list[LabelConfig] = field(default_factory=list)
    on_label: Optional[Callable[[str], None]] = None
    _listener: Optional[keyboard.Listener] = None
    _key_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self._build_key_map()

    def _build_key_map(self):
        """Build mapping from key names to labels."""
        self._key_map = {}
        special_keys = {"space", "tab", "enter", "esc", "backspace"}
        for config in self.configs:
            key = config.key.lower()
            # Handle function keys and special keys
            if key.startswith("f") and key[1:].isdigit():
                self._key_map[f"Key.{key}"] = config.label
            elif key in special_keys:
                self._key_map[f"Key.{key}"] = config.label
            else:
                self._key_map[key] = config.label

    def add_label(self, key: str, label: str, description: str = ""):
        """Add a new label hotkey."""
        self.configs.append(LabelConfig(key=key, label=label, description=description))
        self._build_key_map()

    def _on_press(self, key):
        """Handle key press."""
        try:
            key_str = str(key).replace("'", "")
        except AttributeError:
            key_str = str(key)

        if key_str in self._key_map:
            label = self._key_map[key_str]
            if self.on_label:
                self.on_label(label)

    def start(self):
        """Start listening for hotkeys."""
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()

    def stop(self):
        """Stop listening."""
        if self._listener:
            self._listener.stop()
            self._listener = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def print_bindings(self):
        """Print current key bindings."""
        print("Label hotkeys:")
        for config in self.configs:
            desc = f" - {config.description}" if config.description else ""
            print(f"  [{config.key}] → {config.label}{desc}")
