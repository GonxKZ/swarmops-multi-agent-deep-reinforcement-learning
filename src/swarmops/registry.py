"""Components of one kind, found by importing every module of a package. Adding one is adding a file."""

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swarmops.contracts.config import Component, Strict


@dataclass(frozen=True, slots=True)
class _Entry[T]:
    options: type[Strict]
    build: Callable[[Any], T]


class Registry[T]:
    """A module registers itself when it is imported, and imports its optional dependencies only when it is built."""

    def __init__(self, package: str) -> None:
        self._package = package
        self._entries: dict[str, _Entry[T]] = {}
        self._loaded = False

    def add[O: Strict](self, name: str, options: type[O]) -> Callable[[Callable[[O], T]], Callable[[O], T]]:
        """Decorate the class or function that builds the component from its options."""

        def register(build: Callable[[O], T]) -> Callable[[O], T]:
            if name in self._entries:
                raise ValueError(f"{self._package}: {name!r} is registered twice")
            self._entries[name] = _Entry(options, build)
            return build

        return register

    def names(self) -> tuple[str, ...]:
        self._load()
        return tuple(sorted(self._entries))

    def options(self, component: Component) -> Strict:
        """Validate the options without building anything."""
        return self._find(component.name).options.model_validate(component.options)

    def build(self, component: Component) -> T:
        return self._find(component.name).build(self.options(component))

    def describe(self, component: Component) -> Component:
        """The same component with every option written down, for the files of results.

        Options that are a `Path` stay out: they say where a file was on one computer, and `Weights` says which file.
        """
        options = self.options(component)
        paths = {name for name in type(options).model_fields if isinstance(getattr(options, name), Path)}
        return Component(name=component.name, options=options.model_dump(mode="json", exclude=paths))

    def _find(self, name: str) -> _Entry[T]:
        self._load()
        if name not in self._entries:
            raise ValueError(f"{self._package}: {name!r} is not one of {', '.join(sorted(self._entries))}")
        return self._entries[name]

    def _load(self) -> None:
        if not self._loaded:
            for module in pkgutil.iter_modules(importlib.import_module(self._package).__path__):
                importlib.import_module(f"{self._package}.{module.name}")
            self._loaded = True
