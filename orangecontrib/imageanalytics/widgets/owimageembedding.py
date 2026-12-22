import logging
from types import SimpleNamespace
from typing import Optional

import requests
from AnyQt.QtCore import Qt, QItemSelectionModel
from AnyQt.QtGui import QStandardItem, QStandardItemModel
from AnyQt.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHeaderView,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTableView,
)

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


KeyRole = Qt.UserRole + 1
DOWNLOADED_COLUMN = 5


class Result(SimpleNamespace):
    embedding: Optional[Table] = None
    skip_images: Optional[Table] = None
    num_skipped: int = None


def run_embedding(
    images: Table,
    file_paths_attr: Variable,
    embedder_name: str,
    state: TaskState,
) -> Result:
    """
    Run the embedding process

    Parameters
    ----------
    images
        Data table with images to embed.
    file_paths_attr
        The column of the table with images.
    embedder_name
        The name of selected embedder.
    state
        State object used for controlling and progress.

    Returns
    -------
    The object that holds embedded images, skipped images, and number
    of skipped images.
    """

    embedder = ImageEmbedder(model=embedder_name)
    if not embedder.is_cached():
        def download_callback(count, total):
            if state.is_interruption_requested():
                raise Exception()  # pylint: disable=broad-exception-raised
            if total > 0:
                state.set_progress_value(count / total * 100)
        state.set_status("Downloading model ...")
        try:
            embedder.download(progress_callback=download_callback)
        finally:
            state.set_status("")
            state.set_progress_value(0)

    def callback(s):
        if state.is_interruption_requested():
            raise Exception()  # pylint: disable=broad-exception-raised
        state.set_progress_value(s * 100)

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
        no_connection = Msg(
            "The model could not be downloaded. Please check the internet "
            "connection."
        )
        download_error = Msg("The model could not be downloaded: {}")
        unexpected_error = Msg("Embedding error: {}")

    settings_version = 3
    cb_image_attr_current_id = Setting(default=0)

    current_embedder: str = Setting(DEFAULT_EMBEDDER)
    #: name of a removed embedder that was replaced at settings migration
    replaced_embedder: str = Setting("", schema_only=True)
    _previous_attr_id = None
    _previous_embedder_id = None

    _NO_DATA_INFO_TEXT = "No data on input."

    def __init__(self):
        OWWidget.__init__(self)
        ConcurrentWidgetMixin.__init__(self)

        self.embedders = list(EMBEDDERS_INFO)
        if self.current_embedder not in EMBEDDERS_INFO:
            self.current_embedder = DEFAULT_EMBEDDER
        self._image_attributes = None
        self._input_data = None
        self._log = logging.getLogger(__name__)
        self._task = None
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
            fieldGrowthPolicy=QFormLayout.AllNonFixedFieldsGrow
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
        form.addRow("Image attribute:", self.cb_image_attr)
        box.layout().addLayout(form)

        self.embedders_model = QStandardItemModel(self)
        self.embedders_model.setHorizontalHeaderLabels(
            ["Model", "Year", "Size", "Dims", "Typical use", ""]
        )
        tooltips = [None, "Year of publication", "Number of parameters",
                    "Embedding dimensions", None, "Downloaded"]
        for column, tip in enumerate(tooltips):
            if tip:
                self.embedders_model.horizontalHeaderItem(column).setToolTip(tip)
        for key in self.embedders:
            info = EMBEDDERS_INFO[key]
            row = [
                QStandardItem(info["name"]),
                QStandardItem(str(info["year"])),
                QStandardItem(info["size"]),
                QStandardItem(str(info["dims"])),
                QStandardItem(info["use"]),
                QStandardItem(),
            ]
            row[0].setData(key, KeyRole)
            for item in row:
                item.setEditable(False)
                item.setToolTip(info["description"])
            for item in row[1:4]:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row[DOWNLOADED_COLUMN].setTextAlignment(Qt.AlignCenter)
            self.embedders_model.appendRow(row)

        view = self.embedders_view = QTableView(
            selectionBehavior=QAbstractItemView.SelectRows,
            selectionMode=QAbstractItemView.SingleSelection,
            editTriggers=QAbstractItemView.NoEditTriggers,
            showGrid=False,
            cornerButtonEnabled=False,
            wordWrap=False,
            horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff,
        )
        view.setModel(self.embedders_model)
        view.verticalHeader().hide()
        view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        header = view.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setHighlightSections(False)
        view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        box.layout().addWidget(view)

        self._update_download_marks()
        self._fit_view()
        self._select_embedder_row()
        view.selectionModel().selectionChanged.connect(self._on_embedder_selected)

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

    def _fit_view(self):
        view = self.embedders_view
        view.resizeColumnsToContents()
        header = view.horizontalHeader()
        width = sum(header.sectionSize(i) for i in range(header.count()))
        height = header.sizeHint().height() + sum(
            view.rowHeight(i) for i in range(self.embedders_model.rowCount())
        )
        frame = 2 * view.frameWidth()
        view.setMinimumWidth(width + frame + 24)
        view.setFixedHeight(height + frame)

    def _select_embedder_row(self):
        row = self.embedders.index(self.current_embedder)
        index = self.embedders_model.index(row, 0)
        self.embedders_view.selectionModel().select(
            index,
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )
        self.embedders_view.setCurrentIndex(index)
        self.embedders_view.scrollTo(index)

    def _update_download_marks(self):
        for row, key in enumerate(self.embedders):
            info = EMBEDDERS_INFO[key]
            cached = info["model"].is_cached()
            item = self.embedders_model.item(row, DOWNLOADED_COLUMN)
            item.setText("✓" if cached else "")
            if not info["download"]:
                tip = "Included with the add-on"
            elif cached:
                tip = "Downloaded"
            else:
                tip = f"Downloads ≈{info['download']:,} MB on first use"
            item.setToolTip(tip)

    def _on_embedder_selected(self):
        rows = self.embedders_view.selectionModel().selectedRows()
        if not rows:  # keep the selection
            self._select_embedder_row()
            return
        self.set_current_embedder(rows[0].data(KeyRole))

    def set_current_embedder(self, key):
        """Set current selected embedder

        `key` must key into EMBEDDERS_INFO
        """
        assert key in EMBEDDERS_INFO
        if self.current_embedder != key:
            self.current_embedder = key
            self._select_embedder_row()
            self.Warning.embedder_replaced.clear()
            self.cancel()
            self.commit.deferred()

    @gui.deferred
    def commit(self):
        if not self._image_attributes or self._input_data is None:
            self.clear_outputs()
            return

        self.cancel_button.setDisabled(False)

        embedder_name = self.current_embedder
        image_attribute = self._image_attributes[self.cb_image_attr_current_id]
        self.Error.clear()
        self.start(
            run_embedding, self._input_data, image_attribute, embedder_name
        )

    def on_done(self, result: Result) -> None:
        """
        Invoked when task is done.

        Parameters
        ----------
        result
            Embedding results.
        """
        self.cancel_button.setDisabled(True)
        self._update_download_marks()
        assert len(self._input_data) == len(result.embedding or []) + len(
            result.skip_images or []
        )
        self._send_output_signals(result)

    def on_exception(self, ex: Exception) -> None:
        """
        When an exception occurs during the calculation.

        Parameters
        ----------
        ex
            Exception occurred during the embedding.
        """
        log = logging.getLogger(__name__)
        log.debug(ex, exc_info=ex)
        self.cancel_button.setDisabled(True)
        self._update_download_marks()
        if isinstance(ex, (requests.ConnectionError, requests.Timeout)):
            self.Error.no_connection()
        elif isinstance(ex, requests.HTTPError):
            self.Error.download_error(str(ex))
        else:
            self.Error.unexpected_error(str(ex), exc_info=ex)
        self.clear_outputs()

    def cancel(self):
        self.cancel_button.setDisabled(True)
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
            Result(embedding=None, skpped_images=None, num_skipped=0)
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
