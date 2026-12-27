"""Версия и номер сборки Shorts Cutter — единый источник для Python- и exe-версии."""
from __future__ import annotations

APP_NAME = "Shorts Cutter"
APP_VERSION = "0.2.0"
APP_BUILD = "20261227"

# Псевдонимы для удобства импорта
VERSION = APP_VERSION
BUILD = APP_BUILD


def version_string() -> str:
    return f"{APP_VERSION} (build {APP_BUILD})"
