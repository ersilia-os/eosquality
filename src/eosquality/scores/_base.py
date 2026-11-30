"""Common scaffolding for the per-score components.

Every score class persists its own state in a subfolder, next to the state of
its modality (``<root>/shared/`` or ``<root>/training_sets/``).
:class:`ScoreComponent` owns that boilerplate, with one subclass per modality
(:class:`ReferenceComponent`, :class:`TrainingComponent`), so each score only
implements its own ``_save_own`` / ``_load_own`` pair. The time and duration of a fit
are kept in memory only: nothing in a score's folder depends on when or
where it was fitted.

Standalone use (``Typicality().fit(...).save(root)`` then
``Typicality.load(root)``) writes and reads ``shared/`` itself. The
:class:`~eosquality.quality.ErsiliaQuality` orchestrator instead writes
``shared/`` once and passes the loaded state into each component's
``load(root, shared=...)``, so the shared state is written and read only
once per artifact.
"""

from __future__ import annotations

import pathlib
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Self

from eosquality import _files
from eosquality.shared.io import load_shared, save_shared
from eosquality.shared.state import SharedFitState

if TYPE_CHECKING:  # the training state imports FPSim2
    from eosquality.training.state import TrainingFitState


class ScoreComponent:
    """Base class of every score component.

    A component is fitted on the state of its modality (its *upstream*: the
    shared fit state of the reference modality, or the training sets), which
    it also needs at run time. :class:`ReferenceComponent` and
    :class:`TrainingComponent` each handle one upstream; a score subclasses
    one of them, sets :attr:`NAME` (also its subfolder name), implements
    :attr:`is_fitted_`, :meth:`_save_own` and :meth:`_load_own`, and calls
    :meth:`_finish_fit` at the end of ``fit``.
    """

    NAME: ClassVar[str] = ""

    def __init__(self) -> None:
        self._fit_duration_seconds: float | None = None
        self._fit_timestamp: str | None = None

    # ------------------------------------------------------------------
    # Fit bookkeeping
    # ------------------------------------------------------------------

    def _finish_fit(self, t0: float) -> None:
        """Record wall-clock duration since ``t0`` and a UTC timestamp."""
        self._fit_duration_seconds = float(time.perf_counter() - t0)
        self._fit_timestamp = datetime.now(tz=UTC).isoformat()

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, root: str | pathlib.Path) -> pathlib.Path:
        """Persist the upstream state and this component's subfolder.

        Parameters
        ----------
        root : str or pathlib.Path
            Folder to write into.

        Returns
        -------
        pathlib.Path
            ``root``.
        """
        self._check_fitted()
        self._save_upstream(pathlib.Path(root))
        return self.save_component(root)

    def save_component(self, root: str | pathlib.Path) -> pathlib.Path:
        """Persist only this component's own subfolder (no upstream state).

        Used by :class:`~eosquality.quality.ErsiliaQuality`, which writes
        the upstream state once for all components.

        Parameters
        ----------
        root : str or pathlib.Path
            Folder to write the component subfolder into.

        Returns
        -------
        pathlib.Path
            ``root``.
        """
        self._check_fitted()
        folder = pathlib.Path(root) / self.NAME
        folder.mkdir(parents=True, exist_ok=True)
        self._save_own(folder)
        return pathlib.Path(root)

    @classmethod
    def _load(cls, root: str | pathlib.Path, upstream: Any) -> Self:
        """Reconstruct from ``<root>/``; ``upstream`` is read from disk when ``None``."""
        folder = pathlib.Path(root) / cls.NAME
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Expected {cls.NAME} artifacts at {folder}, but the folder "
                "does not exist."
            )
        instance = cls()
        instance._set_upstream(
            cls._load_upstream(pathlib.Path(root)) if upstream is None else upstream
        )
        instance._load_own(folder)
        instance._check_fitted()
        return instance

    def _save_upstream(self, root: pathlib.Path) -> None:
        raise NotImplementedError

    @classmethod
    def _load_upstream(cls, root: pathlib.Path) -> Any:
        raise NotImplementedError

    def _set_upstream(self, upstream: Any) -> None:
        raise NotImplementedError

    def _save_own(self, folder: pathlib.Path) -> None:
        raise NotImplementedError

    def _load_own(self, folder: pathlib.Path) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def is_fitted_(self) -> bool:
        """Whether the component is fitted (or loaded).

        Returns
        -------
        bool
        """
        raise NotImplementedError

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"{type(self).__name__} must be fitted (or loaded) before use."
            )

    def _check_columns(self, saved: list[str], expected: list[str], file: str) -> None:
        """Require a saved file to describe exactly the columns of the upstream state."""
        if list(saved) != list(expected):
            raise ValueError(
                f"{self.NAME}/{file} columns do not match the columns of the "
                "state it was saved with."
            )


class ReferenceComponent(ScoreComponent):
    """A score of the reference modality: fitted on the shared fit state."""

    def __init__(self) -> None:
        super().__init__()
        self._shared: SharedFitState | None = None

    @classmethod
    def load(
        cls, root: str | pathlib.Path, *, shared: SharedFitState | None = None
    ) -> Self:
        """Reconstruct from ``<root>/``.

        Parameters
        ----------
        root : str or pathlib.Path
            Folder holding the component subfolder (and ``shared/``).
        shared : SharedFitState, optional
            Already-loaded shared state (the orchestrator passes it); read
            from ``<root>/shared/`` otherwise.

        Returns
        -------
        ReferenceComponent
            The loaded component.
        """
        return cls._load(root, shared)

    def _save_upstream(self, root: pathlib.Path) -> None:
        save_shared(self.shared_, root)

    @classmethod
    def _load_upstream(cls, root: pathlib.Path) -> SharedFitState:
        return load_shared(root)

    def _set_upstream(self, upstream: SharedFitState) -> None:
        self._shared = upstream

    @property
    def shared_(self) -> SharedFitState:
        """The shared fit state.

        Returns
        -------
        SharedFitState
        """
        if self._shared is None:
            raise RuntimeError(
                f"{type(self).__name__} must be fitted (or loaded) before use."
            )
        return self._shared


class TrainingComponent(ScoreComponent):
    """A score of the training modality: fitted on the training sets."""

    def __init__(self) -> None:
        super().__init__()
        self._training: TrainingFitState | None = None

    @classmethod
    def load(
        cls, root: str | pathlib.Path, *, training: TrainingFitState | None = None
    ) -> Self:
        """Reconstruct from ``<root>/``.

        Parameters
        ----------
        root : str or pathlib.Path
            Folder holding the component subfolder (and ``training_sets/``).
        training : TrainingFitState, optional
            Already-loaded training state (the orchestrator passes it); read
            from ``<root>/training_sets/`` otherwise.

        Returns
        -------
        TrainingComponent
            The loaded component.
        """
        return cls._load(root, training)

    def _save_upstream(self, root: pathlib.Path) -> None:
        from eosquality.training.state import save_training_state

        save_training_state(self.training_, root)

    @classmethod
    def _load_upstream(cls, root: pathlib.Path) -> TrainingFitState:
        from eosquality.training.state import load_training_state

        return load_training_state(root)

    def _set_upstream(self, upstream: TrainingFitState) -> None:
        self._training = upstream

    @property
    def training_(self) -> TrainingFitState:
        """The training sets and their indices.

        Returns
        -------
        TrainingFitState
        """
        if self._training is None:
            raise RuntimeError(
                f"{type(self).__name__} must be fitted (or loaded) before use."
            )
        return self._training


def require_file(path: pathlib.Path, component: str) -> pathlib.Path:
    """Raise a uniform "incomplete artifact" error when ``path`` is missing.

    Parameters
    ----------
    path : pathlib.Path
        Required file.
    component : str
        Component name for the error message.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. The {component} artifact is incomplete (or was "
            "written by an incompatible eosquality version) and must be refit."
        )
    return path


def read_json(path: pathlib.Path, component: str) -> dict[str, Any]:
    """Read a required JSON file from a component folder.

    Parameters
    ----------
    path : pathlib.Path
        Required JSON file.
    component : str
        Component name for the error message.

    Returns
    -------
    dict
        The parsed JSON.
    """
    return _files.read_json(require_file(path, component))
