"""Версия и номер сборки Shorts Cutter — единый источник для Python- и exe-версии."""
from __future__ import annotations

APP_NAME = "Shorts Cutter"
APP_VERSION = "0.2.2"
APP_BUILD = "20270101"

# Псевдонимы для удобства импорта
VERSION = APP_VERSION
BUILD = APP_BUILD


def version_string() -> str:
    return f"{APP_VERSION} (build {APP_BUILD})"
