"""Exception hierarchy. All errors subclass ``ValueError`` so callers can catch broadly."""

from __future__ import annotations


class ECGError(ValueError):
    """Base class for all ecg_analyzer errors."""


class SignalTooShortError(ECGError):
    """The recording is too short for the requested analysis."""


class InvalidParameterError(ECGError):
    """A parameter is outside its valid range."""


class InsufficientBeatsError(ECGError):
    """Too few RR intervals for the requested metric."""
