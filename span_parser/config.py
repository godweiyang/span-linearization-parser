"""Hyperparameter container exposed to argparse."""

from __future__ import annotations

from typing import Any


class HParams:
    """A tiny attribute bag that knows how to populate an argparse parser.

    Only non-underscore, non-method attributes are treated as hyperparameters.
    Booleans get a ``--no-<name>`` flag when their default is ``True`` and a
    ``--<name>`` store-true flag otherwise.
    """

    _skip_keys = {"populate_arguments", "set_from_args", "print", "to_dict"}

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def __setitem__(self, item: str, value: Any) -> None:
        if not hasattr(self, item):
            raise KeyError(f"Hyperparameter {item} has not been declared yet")
        setattr(self, item, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            k: self[k]
            for k in dir(self)
            if not k.startswith("_") and k not in self._skip_keys
        }

    def populate_arguments(self, parser: Any) -> None:
        for k in dir(self):
            if k.startswith("_") or k in self._skip_keys:
                continue
            v = self[k]
            flag = k.replace("_", "-")
            if type(v) in (int, float):
                parser.add_argument(f"--{flag}", type=type(v), default=v)
            elif isinstance(v, bool):
                if not v:
                    parser.add_argument(f"--{flag}", action="store_true")
                else:
                    parser.add_argument(f"--no-{flag}", action="store_false")

    def set_from_args(self, args: Any) -> None:
        for k in dir(self):
            if k.startswith("_") or k in self._skip_keys:
                continue
            if hasattr(args, k):
                self[k] = getattr(args, k)
            elif hasattr(args, f"no_{k}"):
                self[k] = getattr(args, f"no_{k}")

    def print(self) -> None:
        for k in dir(self):
            if k.startswith("_") or k in self._skip_keys:
                continue
            print(k, repr(self[k]))
