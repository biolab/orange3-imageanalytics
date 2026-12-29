import unittest
from unittest.mock import patch

import numpy as np
import requests
from AnyQt.QtCore import Qt, QItemSelectionModel

from Orange.data import Table
from Orange.widgets.tests.base import WidgetTest
from orangecontrib.imageanalytics.image_embedder import (
    MODELS, DEFAULT_EMBEDDER, ImageEmbedder
)
from orangecontrib.imageanalytics.widgets.owimageembedding import (
    OWImageEmbedding, KeyRole, DOWNLOADED_COLUMN
)
from orangecontrib.imageanalytics.widgets.tests.utils import load_images

EMBEDDER = "orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder"


class DummyCorpus(Table):
    pass


class TestOWImageEmbedding(WidgetTest):
    def setUp(self):
        super().setUp()
        # SqueezeNet is included with the add-on, so tests need no download
        self.widget = self.create_widget(
            OWImageEmbedding, stored_settings={"__version__": 3, "current_embedder": "squeezenet"}
        )

    def get_output(self, output=None, widget=None, wait=5000, check_error=True):
        w = widget or self.widget
        res = super().get_output(output, widget, wait)
        if check_error and w.Error.unexpected_error.is_shown():
            message = str(w.Error.unexpected_error)
            if w.Error.unexpected_error.tb:
                message += f"\n{w.Error.unexpected_error.tb}"
            raise Exception(message)
        return res

    def select_row(self, key):
        w = self.widget
        row = list(MODELS).index(key)
        w.embedders_view.selectionModel().select(
            w.embedders_model.index(row, 0),
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )

    def test_not_image_data(self):
        self.send_signal(self.widget.Inputs.images, Table("iris"))
        self.assertTrue(self.widget.Warning.no_image_attribute.is_shown())

    def test_none_data(self):
        table = Table("iris")[:0]
        self.send_signal(self.widget.Inputs.images, table)
        self.send_signal(self.widget.Inputs.images, None)

    def test_data_corpus(self):
        table = DummyCorpus(load_images())
        self.send_signal(self.widget.Inputs.images, table)
        results = self.get_output(self.widget.Outputs.embeddings)
        self.assertIsInstance(results, DummyCorpus)
        self.assertEqual(len(results), len(table))

    def test_data_regular_table(self):
        table = load_images()
        self.send_signal(self.widget.Inputs.images, table)
        results = self.get_output(self.widget.Outputs.embeddings)
        self.assertIsInstance(results, Table)
        self.assertEqual(len(results), len(table))
        self.assertEqual(results.X.shape[1], MODELS["squeezenet"]["dims"])

    def test_skipped_images(self):
        table = load_images()
        self.send_signal(self.widget.Inputs.images, table)
        self.assertIsNone(self.get_output(self.widget.Outputs.skipped_images))

        del table.domain.metas[0].attributes["origin"]
        with table.unlocked():
            table[:, "Images"] = "http://www.none.com/image.jpg"
        self.send_signal(self.widget.Inputs.images, table)
        skipped = self.get_output(self.widget.Outputs.skipped_images, wait=10000)
        self.assertIsInstance(skipped, Table)
        self.assertEqual(len(skipped), len(table))
        self.assertTrue(self.widget.Warning.images_skipped.is_shown())

    def test_table(self):
        w = self.create_widget(OWImageEmbedding)
        model = w.embedders_model
        self.assertEqual(model.rowCount(), len(MODELS))
        self.assertEqual(
            [model.item(row, 0).data(KeyRole) for row in range(model.rowCount())],
            list(MODELS),
        )
        self.assertEqual(model.headerData(4, Qt.Horizontal), "Typical use")
        for row, info in enumerate(MODELS.values()):
            self.assertEqual(model.item(row, 0).text(), info["name"])
            self.assertEqual(model.item(row, 3).text(), str(info["dims"]))
            self.assertEqual(model.item(row, 4).text(), info["use"])
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER)
        rows = w.embedders_view.selectionModel().selectedRows()
        self.assertEqual(rows[0].data(KeyRole), DEFAULT_EMBEDDER)

    def test_download_marks(self):
        model = self.widget.embedders_model
        with patch.object(MODELS["resnet18-local"]["model"], "is_cached",
                          return_value=False):
            self.widget._update_download_marks()
        row = list(MODELS).index("resnet18-local")
        self.assertEqual(model.item(row, DOWNLOADED_COLUMN).text(), "")
        self.assertIn("MB", model.item(row, DOWNLOADED_COLUMN).toolTip())
        row = list(MODELS).index("squeezenet")
        self.assertEqual(model.item(row, DOWNLOADED_COLUMN).text(), "✓")

    def test_embedder_changed(self):
        w = self.widget
        self.send_signal(w.Inputs.images, load_images())
        self.wait_until_finished()
        with patch.object(w.commit, "deferred") as commit:
            self.select_row("resnet18-local")
            self.assertEqual(w.current_embedder, "resnet18-local")
            commit.assert_called_once()

    def test_keep_selection(self):
        w = self.widget
        w.embedders_view.selectionModel().clearSelection()
        rows = w.embedders_view.selectionModel().selectedRows()
        self.assertEqual(rows[0].data(KeyRole), "squeezenet")

    @patch.object(ImageEmbedder, "is_cached", return_value=False)
    @patch.object(ImageEmbedder, "download")
    def test_download(self, download, _):
        self.send_signal(self.widget.Inputs.images, load_images())
        self.assertIsNotNone(self.get_output(self.widget.Outputs.embeddings))
        download.assert_called_once()
        self.assertIn("progress_callback", download.call_args.kwargs)

    @patch.object(ImageEmbedder, "is_cached", return_value=False)
    @patch.object(ImageEmbedder, "download",
                  side_effect=requests.ConnectionError)
    def test_no_connection(self, *_):
        self.send_signal(self.widget.Inputs.images, load_images())
        self.wait_until_finished()
        self.assertTrue(self.widget.Error.no_connection.is_shown())
        self.assertIsNone(self.get_output(self.widget.Outputs.embeddings))

    @patch.object(ImageEmbedder, "is_cached", return_value=False)
    @patch.object(ImageEmbedder, "download",
                  side_effect=requests.HTTPError("404 Not Found"))
    def test_download_error(self, *_):
        self.send_signal(self.widget.Inputs.images, load_images())
        self.wait_until_finished()
        self.assertTrue(self.widget.Error.download_error.is_shown())

    @patch("orangecontrib.imageanalytics.local_embedder.LocalEmbedder."
           "embedd_data", side_effect=OSError("Failed"))
    def test_unexpected_error(self, _):
        w = self.widget
        self.send_signal(w.Inputs.images, load_images())
        self.wait_until_finished()
        output = self.get_output(w.Outputs.embeddings, check_error=False)
        self.assertIsNone(output)
        self.assertEqual("Embedding error: Failed", str(w.Error.unexpected_error))

        # error is cleared on a successful run
        with patch("orangecontrib.imageanalytics.local_embedder.LocalEmbedder."
                   "embedd_data", side_effect=lambda paths, callback: [[1, 2]] * len(paths)):
            self.send_signal(w.Inputs.images, load_images())
            self.wait_until_finished()
        self.assertFalse(w.Error.unexpected_error.is_shown())

    def test_cancel_embedding(self):
        table = load_images()
        table = Table(
            table.domain,
            np.repeat(table.X, 50, axis=0),
            np.repeat(table.Y, 50, axis=0),
            np.repeat(table.metas, 50, axis=0),
        )
        self.send_signal(self.widget.Inputs.images, table)
        self.widget.cancel_button.click()
        self.wait_until_finished()
        self.assertIsNone(self.get_output(self.widget.Outputs.embeddings))

    def test_rerun_on_new_data(self):
        self.widget._auto_apply = False
        table = load_images()
        self.assertIsNone(self.get_output(self.widget.Outputs.embeddings))

        self.send_signal(self.widget.Inputs.images, table[:3])
        self.wait_until_finished()
        self.assertEqual(3, len(self.get_output(self.widget.Outputs.embeddings)))

        self.send_signal(self.widget.Inputs.images, table[:1])
        self.wait_until_finished()
        self.assertEqual(1, len(self.get_output(self.widget.Outputs.embeddings)))

    def test_unknown_embedder(self):
        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 3, "current_embedder": "unknown"})
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER)

    def test_migration_v2(self):
        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 1,
            "cb_embedder_current_id": 1,
        })
        self.assertEqual(w.current_embedder, "squeezenet")
        self.assertFalse(w.Warning.embedder_replaced.is_shown())

    def test_migration_v3(self):
        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 2, "current_embedder": "inception-v3"})
        self.assertEqual(w.current_embedder, "inception-v3-local")
        self.assertFalse(w.Warning.embedder_replaced.is_shown())

        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 2, "current_embedder": "painters"})
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER)
        self.assertTrue(w.Warning.embedder_replaced.is_shown())
        self.assertIn("Painters", str(w.Warning.embedder_replaced))
        # the warning is shown only once
        settings = w.settingsHandler.pack_data(w)
        self.assertEqual(settings["replaced_embedder"], "")

        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 1, "cb_embedder_current_id": 2})
        self.assertEqual(w.current_embedder, "resnet50-local")
        self.assertIn("VGG-16", str(w.Warning.embedder_replaced))

        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 2, "current_embedder": "convnext_tiny-local"})
        self.assertEqual(w.current_embedder, "convnext_tiny-local")


if __name__ == "__main__":
    unittest.main()
