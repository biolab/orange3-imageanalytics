"""
Card-style list for choosing models.

Each model is presented as a card showing its name, year, size, embedding
dimensions and typical use case, together with indicators for the local
model files: making a model that is not yet downloaded current starts the
download and the card shows a progress indicator, while downloaded models
offer a delete button.

The widget is task-agnostic (image embedding, classification, ...);
concrete tasks provide :class:`Model` adapters describing their models.
"""
from __future__ import annotations

import logging
import os.path
from functools import lru_cache

from AnyQt.QtCore import QEvent, QSize, Qt, QThread, QTimer, Signal, Slot
from AnyQt.QtGui import QColor, QIcon, QKeySequence, QPalette, QShortcut
from AnyQt.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QScrollArea,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from orangecanvas.gui.svgiconengine import StyledSvgIconEngine
from orangewidget.utils.buttons import SimpleButton
from orangewidget.utils.messagewidget import IconWidget

log = logging.getLogger(__name__)

_ICON_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "icons")


@lru_cache(maxsize=None)
def _styled_icon(filename: str) -> QIcon:
    """Return a svg icon colored according to the current color scheme."""
    with open(os.path.join(_ICON_DIR, filename), "rb") as f:
        contents = f.read()
    return QIcon(StyledSvgIconEngine(contents))


#: Status page identifiers shown in the card's status area
STATUS_REMOTE = "remote"      # server-side model, no local file
STATUS_BUNDLED = "bundled"    # local model bundled with the package
STATUS_DOWNLOAD = "download"  # local model available for download
STATUS_PROGRESS = "progress"  # download in progress
STATUS_READY = "ready"        # local model is downloaded
STATUS_ERROR = "error"        # download failed

_CARD_STYLE = """
ModelCard {
    background-color: palette(base);
    border: 1px solid palette(mid);
    border-radius: 10px;
}
ModelCard:hover {
    border-color: palette(highlight);
}
ModelCard:focus {
    border: 1px solid palette(highlight);
}
"""

#: Fraction of the highlight color blended into the card background
#: to indicate the active model; low enough to keep text/icons readable
#: in any color scheme.
_ACTIVE_TINT = 0.3

#: Tooltip shown on cards whose model is not downloaded yet
_DOWNLOAD_TOOLTIP = (
    "The model file is downloaded automatically when the model becomes"
    " current")

#: Tooltip shown on cards whose model is bundled with the package
_BUNDLED_TOOLTIP = "Included with the add-on"

#: Size of the status icons in pixels
_ICON_SIZE = 16

#: Color of positive status text ("Downloaded", "Ready"); matches the
#: PositiveText color of Check.svg
_POSITIVE_COLOR = "#27ae60"


def _style_secondary_text(label: QLabel):
    """Dim a label's text and shrink it slightly (secondary information)."""
    color = QColor(label.palette().color(QPalette.WindowText))
    color.setAlpha(150)
    label.setStyleSheet(
        f"color: rgba({color.red()}, {color.green()},"
        f" {color.blue()}, {color.alpha()});")
    font = label.font()
    font.setPointSizeF(max(1, font.pointSizeF() - 2))
    label.setFont(font)


class Model:
    """
    Generic interface for a model shown on a :class:`ModelCard`.

    Concrete tasks (image embedding, classification, ...) provide adapters
    implementing this interface. The card list only relies on the metadata
    attributes and the methods below.

    Attributes
    ----------
    key : str
        Model identifier.
    name : str
        Display name.
    year, size, dims
        Metadata shown in the card's meta line (publication year, number
        of parameters and embedding dimensions).
    use : str
        Typical use case shown on the card.
    download_mb : int
        Approximate download size in megabytes; shown in the download
        tooltip. ``None`` or 0 when not applicable.
    is_local : bool
        The model has local files to manage.
    can_download : bool
        The local files can be downloaded.
    can_delete : bool
        Downloaded local files can be deleted.
    """

    name: str = ""
    year = None
    size = None
    dims = None
    use: str = ""
    download_mb = None
    is_local: bool = False
    can_download: bool = False
    can_delete: bool = False

    def __init__(self, key: str = ""):
        self.key = key

    def is_downloaded(self) -> bool:
        """Return ``True`` if no download is needed for this model."""
        return True

    def download(self, progress_callback=None):
        """Download the model files.

        ``progress_callback`` is called as ``progress_callback(count,
        total)`` with the number of bytes downloaded so far and the total
        number of bytes (``total`` may be 0 when unknown).
        """
        raise NotImplementedError

    def remove(self):
        """Delete the downloaded model files."""
        pass


class _DownloadWorker(QThread):
    """
    Download a model in the background and report progress.

    Signals
    -------
    progress (int)
        Download progress in percent (0 - 100).
    completed (bool, str)
        ``(success, error_message)``; ``success`` is ``True`` when the
        download completed without errors.
    """

    progress = Signal(int)
    #: emitted when the download finishes with ``(success, error)``
    completed = Signal(bool, str)

    def __init__(self, model: Model, parent=None):
        super().__init__(parent)
        self._model = model
        self._interrupted = False

    def request_interruption(self):
        """Request that the download is aborted at the next opportunity."""
        self._interrupted = True

    def run(self):
        try:
            self._model.download(progress_callback=self._report_progress)
        except InterruptedError:
            # interruption is not an error
            self.completed.emit(True, "")
        except Exception as ex:
            log.debug("Model download failed", exc_info=True)
            self.completed.emit(False, str(ex))
        else:
            self.completed.emit(True, "")

    def _report_progress(self, count, total):
        if self._interrupted:
            raise InterruptedError("download interrupted")
        # total may be 0 or None when unknown
        if total:
            self.progress.emit(min(100, int(count * 100 / total)))


class StatusWidget(QWidget):
    """A compact status indicator: an optional styled icon followed by text.

    Model cards show it in their status area to report states such as
    "Download", "Downloaded" or a download error. The icon is colored
    according to the current color scheme.

    Parameters
    ----------
    icon : str
        Filename of the icon shown before the text (from the icons
        directory); an empty string shows text only.
    text : str
        The status text.
    positive : bool
        Show the text in the positive (success) color.
    secondary : bool
        Dim and slightly shrink the text (secondary information).
    word_wrap : bool
        Wrap long text over multiple lines (e.g. error messages).
    """

    def __init__(self, icon: str = "", text: str = "", *,
                 positive: bool = False, secondary: bool = False,
                 word_wrap: bool = False, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        # device-resolution independent rendering
        if icon:
            self._icon_widget = IconWidget(
                iconSize=QSize(_ICON_SIZE, _ICON_SIZE))
            layout.addWidget(self._icon_widget)
            self._icon_widget.setIcon(_styled_icon(icon))
        else:
            self._icon_widget = None
        self._text_label = QLabel(text)
        if word_wrap:
            self._text_label.setWordWrap(True)
        if positive:
            self._text_label.setStyleSheet(f"color: {_POSITIVE_COLOR};")
        elif secondary:
            _style_secondary_text(self._text_label)
        layout.addWidget(self._text_label)

    def set_text(self, text: str):
        """Set the status text."""
        self._text_label.setText(text)


class ModelCard(QFrame):
    """
    A card representing a single :class:`Model`.

    The card shows the model name, year, size, embedding dimensions and
    typical use case. When a local model that is not yet downloaded is
    activated, the download starts automatically and the card shows a
    progress indicator; once downloaded, the card offers a delete button
    (the Del key deletes the model as well, subject to the same
    restrictions).

    The card has two independent highlight states: *active* (the task's
    model in use, shown as a tinted background) and *current* (the
    keyboard highlight, shown through the widget's own focus state) so
    that the two are visually distinct.

    Signals
    -------
    activated
        Emitted when the card is activated by mouse click or by
        Enter/Space key press.
    navigationRequested (int)
        Emitted on Up/Down arrow press with ``-1`` (up) or ``1`` (down).
    pageRequested (int)
        Emitted on PageUp/PageDown press with ``-1`` or ``1``.
    homeRequested, endRequested
        Emitted on Home/End key press.
    downloadFinished (bool, str)
        Emitted when a background download finishes with
        ``(success, error_message)``.
    """

    activated = Signal()
    navigationRequested = Signal(int)
    pageRequested = Signal(int)
    homeRequested = Signal()
    endRequested = Signal()
    downloadFinished = Signal(bool, str)

    def __init__(self, model: Model, parent=None):
        super().__init__(parent)
        self._model = model
        self._worker: _DownloadWorker | None = None
        self._active = False
        self._mouse_pressed = False
        self._stylesheet = ""
        self._status = STATUS_REMOTE
        self._status_pages: dict[str, QWidget] = {}

        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # keyboard equivalent of the delete button
        self._delete_shortcut = QShortcut(QKeySequence(Qt.Key_Delete), self)
        self._delete_shortcut.activated.connect(self.delete_model)

        self._build_ui()
        self.refresh_status()

    # -- public interface ------------------------------------------------

    def model(self) -> Model:
        """Return the model this card represents."""
        return self._model

    def key(self) -> str:
        """Return the key of the model this card represents."""
        return self._model.key

    def display_name(self) -> str:
        """Return the display name of the model."""
        return self._model.name or self._model.key

    def status(self) -> str:
        """Return the identifier of the currently shown status page."""
        return self._status

    def is_downloading(self) -> bool:
        """Return ``True`` while a model download is in progress."""
        return self._worker is not None and self._worker.isRunning()

    def refresh_status(self):
        """Update the status area according to the model's cache state."""
        if self.is_downloading():
            # keep showing the progress page while a download is in flight
            return
        model = self._model
        if not model.is_local:
            self._set_status(STATUS_REMOTE)
        elif not model.can_download:
            self._set_status(STATUS_BUNDLED)
        elif model.is_downloaded():
            self._set_status(STATUS_READY)
        else:
            self._set_status(STATUS_DOWNLOAD)

    def start_download(self):
        """Start downloading the model file in the background."""
        if self.is_downloading():
            return  # pragma: no cover
        self._progress_bar.setValue(0)
        self._worker = _DownloadWorker(self._model, self)
        self._worker.progress.connect(self._progress_bar.setValue)
        self._worker.completed.connect(self._download_finished)
        # start before switching pages so is_downloading() is already true
        self._worker.start()
        self._set_status(STATUS_PROGRESS)

    def delete_model(self):
        """Delete the cached model files."""
        self._model.remove()
        self.refresh_status()

    def _delete_allowed(self) -> bool:
        """Return whether deleting this card's model is currently allowed.

        Deleting the active model would leave the task without a usable
        model; it is only allowed while the card is not active and no
        download is in flight.
        """
        return (self._model.can_delete
                and not self._active
                and not self.is_downloading())

    def set_active(self, active: bool):
        """Mark or unmark the card as the task's active model.

        The active card gets a tinted background, which tells it apart
        from a merely current (keyboard-highlighted) card.
        """
        if self._active == active:
            return  # pragma: no cover
        self._active = active
        self._update_style()
        self._update_delete_availability()

    def _update_delete_availability(self):
        allowed = self._delete_allowed()
        self._delete_button.setEnabled(allowed)
        self._delete_shortcut.setEnabled(allowed)
        self._delete_button.setToolTip(
            "The currently used model cannot be deleted"
            if self._active else
            "Delete the downloaded model file")

    def ensure_downloaded(self):
        """Start the model download if the model is not cached yet."""
        if self._status == STATUS_DOWNLOAD:
            self.start_download()

    def shutdown(self):
        """Request interruption of a running download and wait for it."""
        if self.is_downloading():
            self._worker.request_interruption()
            self._worker.wait(5000)

    # -- ui --------------------------------------------------------------

    def _update_style(self):
        """Recompute the card's stylesheet from its active state (a tinted
        background for the active card)."""
        parts = []
        if self._active:
            highlight = self.palette().color(QPalette.Highlight)
            base = self.palette().color(QPalette.Base)
            tint = QColor(
                round(base.red() + (highlight.red() - base.red()) * _ACTIVE_TINT),
                round(base.green() + (highlight.green() - base.green()) * _ACTIVE_TINT),
                round(base.blue() + (highlight.blue() - base.blue()) * _ACTIVE_TINT),
            )
            parts.append(f"background-color: {tint.name()};")
        if parts:
            stylesheet = "ModelCard {" + " ".join(parts) + " }"
        else:
            stylesheet = ""
        # guard against a setStyleSheet/palette-change loop
        if stylesheet != self._stylesheet:
            self._stylesheet = stylesheet
            self.setStyleSheet(stylesheet)

    def _build_ui(self):
        layout = QGridLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(1)
        layout.setColumnStretch(0, 1)

        header = QHBoxLayout()
        header.setSpacing(8)
        name_label = QLabel(self.display_name())
        font = name_label.font()
        font.setBold(True)
        name_label.setFont(font)
        header.addWidget(name_label)
        if not self._model.is_local:
            header.addWidget(self._remote_chip())
        header.addStretch(1)
        layout.addLayout(header, 0, 0)

        meta_label = QLabel(self._meta_text())
        _style_secondary_text(meta_label)
        layout.addWidget(meta_label, 1, 0)

        # span both text rows so the status widget does not
        # inflate their height
        layout.addWidget(
            self._build_status_widget(), 0, 1, 2, 1,
            Qt.AlignRight | Qt.AlignVCenter)

        use_label = QLabel(self._model.use or "—")
        use_label.setWordWrap(True)
        _style_secondary_text(use_label)
        layout.addWidget(use_label, 2, 0, 1, 2)

    def _remote_chip(self) -> QLabel:
        chip = QLabel("Remote")
        chip.setStyleSheet(
            "background-color: palette(mid);"
            "border-radius: 9px; padding: 2px 10px;")
        return chip

    def _meta_text(self) -> str:
        parts = []
        if self._model.year:
            parts.append(str(self._model.year))
        if self._model.size:
            parts.append(f"{self._model.size} params")
        if self._model.dims:
            parts.append(f"{self._model.dims} dims")
        return " · ".join(parts) if parts else "—"

    def _status_page(self, horizontal: bool = True):
        """Return an empty status page with a zero-margin layout."""
        page = QWidget()
        layout = QHBoxLayout(page) if horizontal else QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        return page, layout

    def _build_status_widget(self) -> QStackedWidget:
        self._status_widget = QStackedWidget()

        # downloadable: indicator only; download starts on activation
        download_page, download_layout = self._status_page()
        download_layout.addStretch(1)
        download_status = StatusWidget(
            "Download.svg", "Download", secondary=True)
        download_layout.addWidget(download_status)
        self._add_status_page(STATUS_DOWNLOAD, download_page)

        # download in progress
        progress_page, progress_layout = self._status_page(horizontal=False)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%p%")
        progress_layout.addWidget(self._progress_bar)
        self._add_status_page(STATUS_PROGRESS, progress_page)

        # downloaded: status indicator and delete button
        ready_page, ready_layout = self._status_page()
        downloaded_status = StatusWidget(
            "Check.svg", "Downloaded", positive=True)
        self._delete_button = SimpleButton(focusPolicy=Qt.NoFocus)
        self._delete_button.setIcon(_styled_icon("Trash.svg"))
        self._delete_button.clicked.connect(self.delete_model)
        self._delete_button.setVisible(self._model.can_delete)
        self._update_delete_availability()
        ready_layout.addWidget(downloaded_status)
        ready_layout.addStretch(1)
        ready_layout.addWidget(self._delete_button)
        self._add_status_page(STATUS_READY, ready_page)

        # download failed: the message and an icon-only retry button
        error_page, error_layout = self._status_page()
        error_layout.setSpacing(6)
        self._error_status = StatusWidget(secondary=True, word_wrap=True)
        retry_button = SimpleButton(focusPolicy=Qt.NoFocus)
        retry_button.setIcon(_styled_icon("Retry.svg"))
        retry_button.setToolTip("Retry the download")
        retry_button.clicked.connect(self.start_download)
        error_layout.addWidget(self._error_status, 1)
        error_layout.addWidget(retry_button)
        self._add_status_page(STATUS_ERROR, error_page)

        # bundled local model (no download needed)
        bundled_page, bundled_layout = self._status_page()
        bundled_status = StatusWidget("Check.svg", "Ready", positive=True)
        bundled_layout.addWidget(bundled_status)
        bundled_layout.addStretch(1)
        self._add_status_page(STATUS_BUNDLED, bundled_page)

        # remote model: nothing to manage locally
        self._add_status_page(STATUS_REMOTE, QWidget())

        return self._status_widget

    def _add_status_page(self, name: str, widget: QWidget):
        self._status_pages[name] = widget
        self._status_widget.addWidget(widget)

    def _set_status(self, status: str):
        self._status = status
        self._status_widget.setCurrentWidget(self._status_pages[status])
        self.setToolTip(self._status_tooltip(status))
        self._update_delete_availability()

    def _status_tooltip(self, status: str) -> str:
        """Return the card's tooltip for the given status page."""
        if status == STATUS_DOWNLOAD:
            mb = self._model.download_mb
            if mb:
                return f"Downloads ≈{mb:,} MB on first use"
            return _DOWNLOAD_TOOLTIP
        if status == STATUS_BUNDLED:
            return _BUNDLED_TOOLTIP
        return ""

    @Slot(bool, str)
    def _download_finished(self, success: bool, error: str):
        # drop the worker before refreshing so it is not seen as
        # still in flight
        self._worker = None
        if success:
            self.refresh_status()
        else:
            self._error_status.set_text(f"Download failed: {error}")
            self._set_status(STATUS_ERROR)
        self.downloadFinished.emit(success, error)

    # -- events ----------------------------------------------------------

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._mouse_pressed = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._mouse_pressed:
                self._mouse_pressed = False
                # a press-and-drag-out cancels the activation
                if self.rect().contains(event.pos()):
                    self.activated.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.activated.emit()
            event.accept()
        elif key == Qt.Key_Up:
            self.navigationRequested.emit(-1)
            event.accept()
        elif key == Qt.Key_Down:
            self.navigationRequested.emit(1)
            event.accept()
        elif key == Qt.Key_PageUp:
            self.pageRequested.emit(-1)
            event.accept()
        elif key == Qt.Key_PageDown:
            self.pageRequested.emit(1)
            event.accept()
        elif key == Qt.Key_Home:
            self.homeRequested.emit()
            event.accept()
        elif key == Qt.Key_End:
            self.endRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class ModelCardList(QScrollArea):
    """
    A scrollable list of :class:`ModelCard` widgets with a single
    current card.

    Signals
    -------
    activated (int)
        Emitted with the index of the card when it is activated by a
        mouse click or by an Enter/Space key press. Keyboard navigation
        only moves the current card and does not emit this signal.
    activeIndexChanged (int)
        Emitted with the new index when the active card changes via
        set_active_index.
    """

    activated = Signal(int)
    activeIndexChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet(_CARD_STYLE)

        self._cards: list[ModelCard] = []
        self._active_index = -1

        container = QWidget()
        self._layout = QVBoxLayout(container)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.setWidget(container)

    def add_model(self, model: Model) -> ModelCard:
        """Append a card for the given model and return it."""
        card = ModelCard(model)
        index = len(self._cards)
        card.activated.connect(lambda i=index: self._card_activated(i))
        card.navigationRequested.connect(
            lambda d, i=index: self._set_current_and_show(i + d))
        card.pageRequested.connect(
            lambda d, i=index: self._page_navigate(i, d))
        card.homeRequested.connect(lambda: self._set_current_and_show(0))
        card.endRequested.connect(
            lambda: self._set_current_and_show(len(self._cards) - 1))
        self._cards.append(card)
        self._layout.insertWidget(self._layout.count() - 1, card)
        return card

    def card_at(self, index: int) -> ModelCard:
        """Return the card at the given index."""
        return self._cards[index]

    def count(self) -> int:
        """Return the number of cards."""
        return len(self._cards)

    def active_index(self) -> int:
        """Return the index of the active card or -1 if none is active."""
        return self._active_index

    def active_card(self) -> ModelCard | None:
        """Return the active card or ``None`` if none is active."""
        if 0 <= self._active_index < len(self._cards):
            return self._cards[self._active_index]
        return None

    def set_active_index(self, index: int):
        """Mark the card at the given index as the active model.

        The active card is highlighted with a tinted background.
        """
        if not 0 <= index < len(self._cards):
            return
        if index == self._active_index:
            return
        old = self._active_index
        if old != -1:
            self._cards[old].set_active(False)
        self._active_index = index
        self._cards[index].set_active(True)
        self.activeIndexChanged.emit(index)

    def _scroll_to(self, index: int):
        """Scroll the card at the given index into view."""
        if 0 <= index < len(self._cards):
            self.ensureWidgetVisible(self._cards[index])

    def refresh_statuses(self):
        """Re-check the cache state of all models and update the cards."""
        for card in self._cards:
            card.refresh_status()

    def shutdown(self):
        """Interrupt and wait for any running downloads."""
        for card in self._cards:
            card.shutdown()

    def changeEvent(self, event):
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange):
            # defer: Qt enum args misbehave in dispatch
            QTimer.singleShot(0, self._color_scheme_changed)
        super().changeEvent(event)

    def _color_scheme_changed(self):
        """Recompute the cards' styles for the new color scheme."""
        for card in self._cards:
            card._update_style()

    def _card_activated(self, index: int):
        self._cards[index].ensure_downloaded()
        self.activated.emit(index)

    def _set_current_and_show(self, index: int):
        """Scroll the card at ``index`` into view and make it current
        (focused), if the index is valid."""
        if not 0 <= index < len(self._cards):
            return
        self._scroll_to(index)
        # focus may have moved to the delete button meanwhile
        self._cards[index].setFocus()

    def _page_navigate(self, index: int, direction: int):
        """Move the current card by roughly one viewport in the given
        direction (PageUp/PageDown)."""
        if not self._cards:
            return  # pragma: no cover
        card_height = self._cards[0].height() + self._layout.spacing()
        if card_height <= 0:
            step = 1  # pragma: no cover
        else:
            step = max(1, self.viewport().height() // card_height)
        target = index + direction * step
        self._set_current_and_show(max(0, min(target, len(self._cards) - 1)))