import logging
from functools import partial
from types import SimpleNamespace
from typing import Callable, Optional

from AnyQt.QtCore import Qt, Signal, Slot
from AnyQt.QtWidgets import QPushButton, QFormLayout, QStyle, QWidget

from Orange.data import Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.concurrent import ConcurrentWidgetMixin, TaskState
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.widget import Input, Msg, Output, OWWidget
from orangecontrib.imageanalytics.image_embedder import \
    MODELS as EMBEDDERS_INFO, DEFAULT_EMBEDDER, REMOVED_EMBEDDERS
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
from orangecontrib.imageanalytics.utils.image_utils import filter_image_attributes
from orangecontrib.imageanalytics.widgets.utils.modelcardlist import (
    Model, ModelCardList,
)

log = logging.getLogger(__name__)


class EmbedderModel(Model):
    """Model adapter for the image embedding task."""

    def __init__(self, key, info):
        super().__init__(key)
        self.name = info["name"]
        self.year = info.get("year")
        self.size = info.get("size")
        self.dims = info.get("dims")
        self.use = info.get("use", "")
        self.download_mb = info.get("download") or None
        model_cls = info.get("model")
        self._model_cls = model_cls
        self.is_local = bool(info.get("is_local")) and model_cls is not None
        self.can_download = (
            self.is_local and hasattr(model_cls, "download_from_hf"))
        self.can_delete = self.can_download

    def is_downloaded(self):
        return not self.is_local or self._model_cls.is_cached()

    def download(self, progress_callback=None):
        self._model_cls.download_from_hf(
            progress_callback=progress_callback)

    def remove(self):
        self._model_cls.remove_cached()


class ModelDownloadError(Exception):
    """The model files could not be downloaded."""


class Result(SimpleNamespace):
    embedding: Optional[Table] = None
    skip_images: Optional[Table] = None
    num_skipped: Optional[int] = None


def _ensure_downloaded(
    model: EmbedderModel,
    state: TaskState,
    download_progress: Optional[Callable[[float], None]] = None,
) -> bool:
    """Download the model files if they are not cached yet.

    Returns ``True`` when a download ran. ``download_progress`` receives
    the download percent and runs in the worker thread; it must be
    thread-safe. An interruption request raises ``InterruptedError``;
    a failing download raises ``ModelDownloadError``.
    """
    if state.is_interruption_requested():
        raise InterruptedError("download interrupted")
    if model.is_downloaded():
        return False
    state.set_status("Downloading model")

    def progress_callback(count, total):
        if state.is_interruption_requested():
            raise InterruptedError("download interrupted")
        if total and total > 0:
            percent = min(100.0, count / total * 100)
            # the download takes the first half of the overall progress
            state.set_progress_value(percent / 2)
            if download_progress is not None:
                download_progress(percent)

    try:
        model.download(progress_callback=progress_callback)
    except InterruptedError:
        raise
    except Exception as ex:
        raise ModelDownloadError(str(ex)) from ex
    finally:
        state.set_status("")
    return True


def run_embedding(
    model: EmbedderModel,
    images: Table,
    file_paths_attr: Variable,
    state: TaskState,
    download_progress: Optional[Callable[[float], None]] = None,
    download_finished: Optional[Callable[[], None]] = None,
) -> Result:
    """
    Download the model files if needed and run the embedding process.

    Download and embedding form a single task, so an interruption
    request (the widget's Cancel button) aborts either phase.

    Parameters
    ----------
    model
        Adapter for the current embedder; its files are downloaded first
        when they are not cached yet.
    images
        Data table with images to embed.
    file_paths_attr
        The column of the table with images.
    state
        State object used for controlling and progress.
    download_progress, download_finished
        Optional thread-safe callbacks reporting the download progress
        (percent) and the completion of the download phase
        (``download_finished`` is called even when the model is cached).

    Returns
    -------
    The object that holds embedded images, skipped images, and number
    of skipped images.
    """
    downloaded = _ensure_downloaded(model, state, download_progress)
    if state.is_interruption_requested():
        raise InterruptedError("embedding interrupted")
    if download_finished is not None:
        download_finished()

    embedder = ImageEmbedder(model=model.key)

    def callback(s):
        if state.is_interruption_requested():
            raise InterruptedError("embedding interrupted")
        # after a download the embedding covers the upper progress half
        state.set_progress_value(50 + s * 50 if downloaded else s * 100)

    emb, skip, n_skip = embedder(images, col=file_paths_attr, callback=callback)
    return Result(embedding=emb, skip_images=skip, num_skipped=n_skip)


class OWImageEmbedding(OWWidget, ConcurrentWidgetMixin):
    name = "Image Embedding"
    description = "Image embedding through deep neural networks."
    keywords = (
        "image embedding, embedding, image, inception, inceptionnext, "
        "squeezenet, resnet, convnext"
    )
    icon = "icons/ImageEmbedding-symbolic.svg"
    priority = 150

    #: ``(key, percent)`` download progress, emitted from the worker thread
    downloadProgress = Signal(str, float)
    #: Emitted with the key when a background download has completed
    downloadFinished = Signal(str)

    want_main_area = False
    buttons_area_orientation = Qt.Vertical
    resizing_enabled = False
    _auto_apply = Setting(default=True)

    class Inputs:
        images = Input("Images", Table)

    class Outputs:
        embeddings = Output("Embeddings", Table, default=True)
        skipped_images = Output("Skipped Images", Table)

    class Warning(OWWidget.Warning):
        embedder_replaced = Msg(
            "{} is no longer available; {} is used instead."
        )
        no_image_attribute = Msg(
            "Please provide data with an image attribute."
        )
        images_skipped = Msg("{} images are skipped.")

    class Error(OWWidget.Error):
        unexpected_error = Msg("Embedding error: {}")
        download_failed = Msg("Model download failed: {}")

    settings_version = 3
    cb_image_attr_current_id = Setting(default=0)

    current_embedder: str = Setting(DEFAULT_EMBEDDER)
    #: name of a removed embedder that was replaced at settings migration
    replaced_embedder: str = Setting("", schema_only=True)
    _previous_attr_id = None

    _NO_DATA_INFO_TEXT = "No data on input."

    def __init__(self):
        OWWidget.__init__(self)
        ConcurrentWidgetMixin.__init__(self)

        self.embedders = list(EMBEDDERS_INFO)
        if self.current_embedder not in EMBEDDERS_INFO:
            self.current_embedder = DEFAULT_EMBEDDER
        self._image_attributes = None
        self._input_data = None
        self._task = None
        self._downloading_key: Optional[str] = None
        self._setup_layout()
        if self.replaced_embedder:
            self.Warning.embedder_replaced(
                self.replaced_embedder,
                EMBEDDERS_INFO[self.current_embedder]["name"]
            )
            self.replaced_embedder = ""

    def _setup_layout(self):
        form = QFormLayout(
            spacing=8,
            labelAlignment=Qt.AlignLeft,
            formAlignment=Qt.AlignLeft,
            fieldGrowthPolicy=QFormLayout.ExpandingFieldsGrow,
        )
        box = gui.widgetBox(self.controlArea, "Settings")

        self.cb_image_attr = gui.comboBox(
            widget=None,
            master=self,
            value="cb_image_attr_current_id",
            label="Image attribute:",
            orientation=Qt.Horizontal,
            callback=self._cb_image_attr_changed,
        )

        self.embedder_models = {
            key: EmbedderModel(key, EMBEDDERS_INFO[key])
            for key in self.embedders
        }
        self.embedder_cards = ModelCardList()
        for key in self.embedders:
            card = self.embedder_cards.add_model(self.embedder_models[key])
            card.retryRequested.connect(self._retry_download)
        self.embedder_cards.setMinimumSize(400, 280)
        self.embedder_cards.activated.connect(self._embedder_activated)
        self.downloadProgress.connect(self._card_download_progress)
        self.downloadFinished.connect(self._card_download_done)

        self.embedder_info = gui.widgetLabel(
            None, EMBEDDERS_INFO[self.current_embedder]["description"]
        )
        # keep the widget's minimum width small for long descriptions
        self.embedder_info.setWordWrap(True)
        self.embedder_cards.set_active_index(
            self.embedders.index(self.current_embedder))

        form.addRow("Image attribute:", self.cb_image_attr)
        # the cards are added as a spanning row under the "Embedder:" label
        form.addRow("Embedder:", QWidget())
        form.setWidget(2, QFormLayout.ItemRole.SpanningRole, self.embedder_cards)
        form.setWidget(3, QFormLayout.ItemRole.SpanningRole, self.embedder_info)
        box.layout().addLayout(form)

        self.auto_commit_widget = gui.auto_commit(
            widget=self.buttonsArea,
            master=self,
            value="_auto_apply",
            label="Apply",
        )

        self.cancel_button = QPushButton(
            "Cancel",
            icon=self.style().standardIcon(QStyle.SP_DialogCancelButton),
        )
        self.cancel_button.clicked.connect(self.cancel)
        self.buttonsArea.layout().addWidget(self.cancel_button)
        self.cancel_button.setDisabled(True)

    def set_input_data_summary(self, data):
        if data is None:
            self.info.set_input_summary(self.info.NoInput)
        else:
            self.info.set_input_summary(
                str(len(data)), f"Data have {len(data)} instances"
            )

    def set_output_data_summary(self, data_emb, data_skip):
        if data_emb is None and data_skip is None:
            self.info.set_output_summary(self.info.NoOutput)
        else:
            success = 0 if data_emb is None else len(data_emb)
            skip = 0 if data_skip is None else len(data_skip)
            self.info.set_output_summary(
                f"{success}",
                f"{success} images successfully embedded ,\n"
                f"{skip} images skipped.",
            )

    @Inputs.images
    def set_data(self, data):
        self.Warning.clear()
        self.set_input_data_summary(data)
        self.cancel()
        self.clear_outputs()

        if not data:
            self._input_data = None
            return

        self._image_attributes = filter_image_attributes(data)
        if not self.cb_image_attr_current_id < len(self._image_attributes):
            self.cb_image_attr_current_id = 0

        self.cb_image_attr.setModel(VariableListModel(self._image_attributes))
        self.cb_image_attr.setCurrentIndex(self.cb_image_attr_current_id)

        if not self._image_attributes:
            self._input_data = None
            self.Warning.no_image_attribute()
            self.clear_outputs()
            return

        self._input_data = data
        self._previous_attr_id = self.cb_image_attr_current_id
        self.commit.now()

    def _cb_image_attr_changed(self):
        if self._previous_attr_id != self.cb_image_attr_current_id:
            # recompute embeddings only when selected value in dropdown changes
            self._previous_attr_id = self.cb_image_attr_current_id
            self.cancel()
            self.commit.deferred()

    def _embedder_activated(self, index: int):
        self.set_current_embedder(self.embedder_cards.card_at(index).key())

    def _finish_download(self):
        """Leave the download state on any card still showing progress."""
        self._downloading_key = None
        for i in range(self.embedder_cards.count()):
            card = self.embedder_cards.card_at(i)
            if card.is_downloading():
                card.end_download()

    def _downloading_card(self):
        """Return the card currently showing a download, if any."""
        if self._downloading_key is not None:
            card = self.embedder_cards.card_for_key(self._downloading_key)
            if card is not None and card.is_downloading():
                return card
        card = self.embedder_cards.active_card()
        if card is not None and card.is_downloading():
            return card
        return None

    @Slot(str, float)
    def _card_download_progress(self, key: str, percent: float):
        """Mirror a background download's progress onto its card."""
        if key == self._downloading_key:
            card = self.embedder_cards.card_for_key(key)
            if card is not None and card.is_downloading():
                card.set_progress(percent)

    @Slot(str)
    def _card_download_done(self, key: str):
        """Switch the card out of the download state once cached."""
        if key == self._downloading_key:
            self._finish_download()

    @Slot(str)
    def _retry_download(self, key: str):
        """Retry a failed download for the model with key."""
        if key not in self.embedder_models:
            return  # pragma: no cover
        switched = key != self.current_embedder
        if switched:
            self.set_current_embedder(key)
        if self._input_data is None:
            card = self.embedder_cards.card_for_key(key)
            if card is not None:
                card.refresh_status()
            self.Error.download_failed.clear()
        elif not switched:
            self.commit.deferred()

    def set_current_embedder(self, key):
        """Set the current embedder

        `key` must key into EMBEDDERS_INFO
        """
        assert key in EMBEDDERS_INFO
        if self.current_embedder != key:
            self.current_embedder = key
            self.embedder_cards.set_active_index(self.embedders.index(key))
            self.embedder_info.setText(
                EMBEDDERS_INFO[key]["description"]
            )
            self.Warning.embedder_replaced.clear()
            self.cancel()
            self.commit.deferred()

    @gui.deferred
    def commit(self):
        self._finish_download()
        if not self._image_attributes or self._input_data is None:
            self.clear_outputs()
            return

        model = self.embedder_models[self.current_embedder]
        card = self.embedder_cards.active_card()
        if card is not None:
            if not model.is_downloaded():
                # the task downloads the model files before embedding; the
                # card shows the progress while it runs
                card.begin_download()
                self._downloading_key = model.key
            else:
                card.refresh_status()

        self.cancel_button.setDisabled(False)

        image_attribute = self._image_attributes[self.cb_image_attr_current_id]
        key = model.key
        self.start(
            run_embedding, model, self._input_data, image_attribute,
            download_progress=partial(self.downloadProgress.emit, key),
            download_finished=partial(self.downloadFinished.emit, key),
        )
        self.Error.unexpected_error.clear()
        self.Error.download_failed.clear()

    def on_done(self, result: Result) -> None:
        """
        Invoked when task is done.

        Parameters
        ----------
        result
            Embedding results.
        """
        self.cancel_button.setDisabled(True)
        self._finish_download()
        assert len(self._input_data) == len(result.embedding or []) + len(
            result.skip_images or []
        )
        self._send_output_signals(result)
        # the model may have been downloaded during the embedding
        self.embedder_cards.refresh_statuses()

    def on_exception(self, ex: Exception) -> None:
        """
        When an exception occurs during the calculation.

        Parameters
        ----------
        ex
            Exception occurred during the embedding.
        """
        log.debug(ex, exc_info=ex)
        self.cancel_button.setDisabled(True)
        card = self._downloading_card()
        if isinstance(ex, InterruptedError):
            # the user cancelled the task; this is not an error
            self.Error.unexpected_error.clear()
            self._finish_download()
            return
        if isinstance(ex, ModelDownloadError) and card is not None:
            self._downloading_key = None
            card.download_failed(str(ex))
            self.Error.download_failed(str(ex), exc_info=ex)
        else:
            # report failures not associated with a card's download
            self._finish_download()
            self.Error.unexpected_error(str(ex), exc_info=ex)
        self.clear_outputs()

    def cancel(self):
        self.cancel_button.setDisabled(True)
        self._finish_download()
        super().cancel()

    def _send_output_signals(self, result: Result) -> None:
        self.Warning.images_skipped.clear()
        self.Outputs.embeddings.send(result.embedding)
        self.Outputs.skipped_images.send(result.skip_images)
        if result.num_skipped != 0:
            self.Warning.images_skipped(result.num_skipped)
        self.set_output_data_summary(result.embedding, result.skip_images)

    def clear_outputs(self):
        self._send_output_signals(
            Result(embedding=None, skip_images=None, num_skipped=0)
        )

    def onDeleteWidget(self):
        self.cancel()
        super().onDeleteWidget()

    @classmethod
    def migrate_settings(cls, settings, version):
        if (version is None or version < 2) \
                and "cb_embedder_current_id" in settings:
            cb_embedder_current_id = settings.pop("cb_embedder_current_id")
            current_embedder = [
                "inception-v3",
                "squeezenet",
                "vgg16",
                "vgg19",
                "painters",
                "deeploc",
                "openface",
            ][cb_embedder_current_id]
            settings["current_embedder"] = current_embedder
        if version is None or version < 3:
            # remote embedders were removed in version 3
            key = settings.get("current_embedder")
            if key in REMOVED_EMBEDDERS:
                name, settings["current_embedder"] = REMOVED_EMBEDDERS[key]
                if key != "inception-v3":  # local Inception v3 is the same
                    settings["replaced_embedder"] = name


if __name__ == "__main__":
    from orangewidget.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWImageEmbedding).run(
        Table("https://datasets.biolab.si/core/bone-healing.xlsx")
    )
