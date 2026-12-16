import unittest
from unittest import mock
from unittest.mock import patch

import numpy as np
from AnyQt.QtCore import Qt, QPoint
from AnyQt.QtTest import QTest

from Orange.data import Table, Domain, StringVariable
from Orange.widgets.tests.base import WidgetTest
from orangecontrib.imageanalytics.image_embedder import MODELS
from orangecontrib.imageanalytics.widgets.owimageembedding import \
    EmbedderModel, OWImageEmbedding, Result
from orangecontrib.imageanalytics.widgets.utils.modelcardlist import (
    STATUS_BUNDLED, STATUS_DOWNLOAD,
)
from orangecontrib.imageanalytics.widgets.tests.utils import load_images

DEFAULT_EMBEDDER = "InceptionNeXt Atto"
DEFAULT_EMBEDDER_KEY = "inceptionnext_atto-local"


def current_embedder_name(w):
    """Return the name of the embedder active in the card list."""
    card = w.embedder_cards.active_card()
    assert card is not None, "No embedder is active in the card list"
    return card.display_name()


def two_image_attr_table():
    """Return a table with two image attributes, for exercising the
    image-attribute dropdown."""
    table = load_images()
    origin = table.domain.metas[0].attributes["origin"]
    second = StringVariable(name="Images2")
    second.attributes["type"] = "image"
    second.attributes["origin"] = origin
    domain = Domain([], [], list(table.domain.metas) + [second])
    return Table(domain, table.X, table.Y,
                 [[*row, row[0]] for row in table.metas])


def click_embedder_card(w, index):
    """Simulate the user clicking the card at the given index."""
    view = w.embedder_cards
    view._scroll_to(index)
    card = view.card_at(index)
    QTest.mouseClick(card, Qt.LeftButton, Qt.NoModifier,
                     QPoint(20, card.height() // 2))


class DummyCorpus(Table):
    pass


class TestOWImageEmbedding(WidgetTest):
    def setUp(self):
        super().setUp()
        # SqueezeNet is included with the add-on, so tests need no download
        self.widget = self.create_widget(
            OWImageEmbedding,
            stored_settings={"__version__": 3, "current_embedder": "squeezenet"})

    def get_output(self, output=None, widget=None, wait=5000, check_error=True):
        w = widget or self.widget
        res = super().get_output(output, widget, wait)
        if check_error and w.Error.unexpected_error.is_shown():
            message = str(w.Error.unexpected_error)
            if w.Error.unexpected_error.tb:
                message += f"\n{w.Error.unexpected_error.tb}"
            raise Exception(message)
        else:
            return res

    def test_not_image_data(self):
        """
        It should not fail when there is a data without images.
        GH-45
        GH-46
        """
        table = Table("iris")
        self.send_signal("Images", table)
        self.assertTrue(self.widget.Warning.no_image_attribute.is_shown())

    def test_none_data(self):
        """
        It should not fail when there is no data.
        GH-46
        """
        table = Table("iris")[:0]
        self.send_signal(self.widget.Inputs.images, table)
        self.send_signal(self.widget.Inputs.images, None)

    def test_data_corpus(self):
        table = load_images()
        table = DummyCorpus(table)

        self.send_signal(self.widget.Inputs.images, table)
        results = self.get_output(self.widget.Outputs.embeddings)

        self.assertIsInstance(results, DummyCorpus)  # check if outputs type
        self.assertEqual(len(results), len(table))

    def test_data_regular_table(self):
        table = load_images()

        self.send_signal(self.widget.Inputs.images, table)
        results = self.get_output(self.widget.Outputs.embeddings)

        self.assertIsInstance(results, Table)  # check if output right type

        # true for zoo since no images are skipped
        self.assertEqual(len(results), len(table))
        self.assertEqual(results.X.shape[1], MODELS["squeezenet"]["dims"])

    def test_skipped_images(self):
        table = load_images()

        self.send_signal(self.widget.Inputs.images, table)
        results = self.get_output(self.widget.Outputs.skipped_images)

        # in case of zoo where all images are present
        self.assertEqual(results, None)

        # all skipped
        del table.domain.metas[0].attributes["origin"]
        with table.unlocked():
            table[:, "Images"] = "http://www.none.com/image.jpg"

        self.send_signal(self.widget.Inputs.images, table)
        skipped = self.get_output(self.widget.Outputs.skipped_images, wait=10000)

        self.assertIsInstance(skipped, Table)
        self.assertEqual(len(skipped), len(table))
        self.assertTrue(self.widget.Warning.images_skipped.is_shown())

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder")
    def test_embedder_changed(self, _):
        """
        We will check whether embedder changes correctly.
        """
        w = self.widget
        table = load_images()

        self.assertEqual(current_embedder_name(w), "SqueezeNet")
        self.send_signal(w.Inputs.images, table)

        # navigation only highlights; activation switches
        atto = w.embedder_cards.card_at(
            w.embedders.index(DEFAULT_EMBEDDER_KEY))
        atto.setFocus()
        self.assertIs(w.focusWidget(), atto)
        self.assertEqual(w.current_embedder, "squeezenet")

        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            QTest.keyClick(atto, Qt.Key_Return)
        self.assertEqual(DEFAULT_EMBEDDER, current_embedder_name(w))
        self.assertEqual(DEFAULT_EMBEDDER_KEY, w.current_embedder)
        self.assertEqual(
            w.embedder_cards.active_index(),
            w.embedders.index(DEFAULT_EMBEDDER_KEY))

    @patch(
        "orangecontrib.imageanalytics.widgets.owimageembedding.run_embedding"
    )
    def test_navigation_does_not_switch_or_rerun(self, run_mock):
        """
        Keyboard navigation only moves the highlight: it neither switches
        the current embedder nor reruns the embedding; Enter activates
        the focused card and reruns the embedding with it.
        """
        w = self.widget
        table = load_images()
        run_mock.return_value = Result(
            embedding=table, skip_images=None, num_skipped=0)

        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 1)

        cards = w.embedder_cards
        active = cards.active_index()
        self.assertEqual(active, w.embedders.index("squeezenet"))
        cards.card_at(active).setFocus()
        QTest.keyClick(cards.card_at(active), Qt.Key_Down)
        QTest.keyClick(cards.card_at(active + 1), Qt.Key_Down)
        # the highlight moved, but the active card and the embedder did not
        self.assertIs(cards.focusWidget(), cards.card_at(active + 2))
        self.assertEqual(cards.active_index(), active)
        self.assertEqual(w.current_embedder, "squeezenet")
        self.assertEqual(run_mock.call_count, 1)

        # Enter activates the focused card
        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            QTest.keyClick(cards.card_at(active + 2), Qt.Key_Return)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(cards.active_index(), active + 2)
        self.assertEqual(w.current_embedder, w.embedders[active + 2])
        self.assertEqual(run_mock.call_args[0][2], w.embedders[active + 2])

    def test_embedder_cards(self):
        """
        Check that the embedder card list has a card per embedder with
        the expected names and that the stored embedder is current.
        """
        w = self.widget
        cards = w.embedder_cards
        self.assertEqual(cards.count(), len(w.embedders))
        self.assertEqual(
            [cards.card_at(i).display_name()
             for i in range(cards.count())],
            [MODELS[key]["name"] for key in w.embedders],
        )
        self.assertEqual(current_embedder_name(w), "SqueezeNet")

    def test_card_model_info(self):
        """
        Each card's model adapter carries all the information the embedder
        table used to show: name, year, size, dimensions, typical use and
        the download size.
        """
        w = self.widget
        for key in w.embedders:
            model = w.embedder_models[key]
            info = MODELS[key]
            self.assertEqual(model.name, info["name"])
            self.assertEqual(model.year, info["year"])
            self.assertEqual(model.size, info["size"])
            self.assertEqual(model.dims, info["dims"])
            self.assertEqual(model.use, info["use"])
            self.assertEqual(model.download_mb, info["download"] or None)

    def test_card_statuses(self):
        """
        The cards report the download state: a model that is not cached
        offers a download with its size, while the bundled SqueezeNet is
        ready to use.
        """
        w = self.widget
        with patch("orangecontrib.imageanalytics.widgets.owimageembedding."
                   "EmbedderModel.is_downloaded", return_value=False):
            w.embedder_cards.refresh_statuses()
        card = w.embedder_cards.card_at(w.embedders.index("resnet18-local"))
        self.assertEqual(card.status(), STATUS_DOWNLOAD)
        self.assertIn("MB", card.toolTip())
        bundled = w.embedder_cards.card_at(w.embedders.index("squeezenet"))
        self.assertEqual(bundled.status(), STATUS_BUNDLED)

    def test_embedder_clicked(self):
        """
        Clicking a card makes that embedder current and updates the embedder info.
        """
        w = self.widget
        row = w.embedders.index(DEFAULT_EMBEDDER_KEY)
        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            click_embedder_card(w, row)
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER_KEY)
        self.assertIs(w.focusWidget(), w.embedder_cards.card_at(row))
        self.assertEqual(w.embedder_cards.active_index(), row)
        self.assertEqual(current_embedder_name(w), DEFAULT_EMBEDDER)
        self.assertEqual(
            w.embedder_info.text(),
            MODELS[DEFAULT_EMBEDDER_KEY]["description"],
        )

    def test_embedder_switching_by_click(self):
        """
        Switching between models by clicking cards updates the current card,
        the current embedder and the info label each time.
        """
        w = self.widget
        keys = ("inception-v3-local", "convnext_atto-local", DEFAULT_EMBEDDER_KEY)
        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            for key in keys:
                click_embedder_card(w, w.embedders.index(key))
                self.assertEqual(w.current_embedder, key)
                self.assertEqual(
                    w.embedder_cards.active_index(), w.embedders.index(key))
                self.assertEqual(
                    w.embedder_info.text(), MODELS[key]["description"])

    @patch(
        "orangecontrib.imageanalytics.widgets.owimageembedding.run_embedding"
    )
    def test_click_reruns_embedding(self, run_mock):
        """
        Clicking a different model reruns the embedding with the clicked
        model; clicking the already current model does not rerun it.
        """
        w = self.widget
        table = load_images()
        run_mock.return_value = Result(
            embedding=table, skip_images=None, num_skipped=0)

        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 1)
        self.assertEqual(
            run_mock.call_args[0][2], w.current_embedder)

        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            click_embedder_card(w, w.embedders.index(DEFAULT_EMBEDDER_KEY))
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(run_mock.call_args[0][2], DEFAULT_EMBEDDER_KEY)

        # clicking the already current model is a no-op
        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            click_embedder_card(w, w.embedders.index(DEFAULT_EMBEDDER_KEY))
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)

    def test_click_without_data(self):
        """
        Clicking a model with no data on the input does not crash
        and does not raise an error.
        """
        w = self.widget
        with patch(
                "orangecontrib.imageanalytics.widgets.utils.modelcardlist."
                "ModelCard.ensure_downloaded"):
            click_embedder_card(w, w.embedders.index("convnext_atto-local"))
        self.assertEqual(w.current_embedder, "convnext_atto-local")
        self.assertFalse(w.Error.unexpected_error.is_shown())

    def test_not_image_data_attributes(self):
        """
        Test change of the attributes when data not images
        """
        w = self.widget
        table = Table("iris")
        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        # it should not crash
        self.widget.embedder_cards.set_active_index(3)

    def test_cancel_embedding(self):
        table = load_images()

        # make table longer that the processing do not finish before click
        table = Table(
            table.domain,
            np.repeat(table.X, 50, axis=0),
            np.repeat(table.Y, 50, axis=0),
            np.repeat(table.metas, 50, axis=0),
        )

        self.send_signal(self.widget.Inputs.images, table)
        self.widget.cancel_button.click()
        self.wait_until_finished()
        results = self.get_output(self.widget.Outputs.embeddings)

        self.assertIsNone(results)

    @patch("orangecontrib.imageanalytics.local_embedder.LocalEmbedder."
           "embedd_data", side_effect=OSError("Connection failed"))
    def test_unexpected_error(self, _):
        """
        In this unittest we will simulate how the widget survives unexpected
        error.
        """
        w = self.widget

        table = load_images()
        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()

        output = self.get_output(w.Outputs.embeddings, check_error=False)
        self.assertIsNone(output)
        self.assertTrue(w.Error.unexpected_error.is_shown())
        self.assertEqual(
            "Embedding error: Connection failed",
            str(w.Error.unexpected_error),
        )

        # the error is cleared on a successful run
        with patch("orangecontrib.imageanalytics.local_embedder.LocalEmbedder."
                   "embedd_data",
                   side_effect=lambda paths, callback: [[1, 2]] * len(paths)):
            self.send_signal(w.Inputs.images, load_images())
            self.wait_until_finished()
        self.assertFalse(w.Error.unexpected_error.is_shown())

    def test_rerun_on_new_data(self):
        """ Check if embedding is automatically rerun on new data """
        self.widget._auto_apply = False
        table = load_images()
        self.assertIsNone(self.get_output(self.widget.Outputs.embeddings))

        self.send_signal(self.widget.Inputs.images, table[:3])
        self.wait_until_finished()
        self.assertEqual(
            3, len(self.get_output(self.widget.Outputs.embeddings))
        )

        self.send_signal(self.widget.Inputs.images, table[:1])
        self.wait_until_finished()
        self.assertEqual(
            1, len(self.get_output(self.widget.Outputs.embeddings))
        )

    def test_interrupted_task_is_not_an_error(self):
        """
        An interrupted task does not raise an error message, while an
        ordinary exception does.
        """
        w = self.widget
        w.on_exception(InterruptedError("embedding interrupted"))
        self.assertFalse(w.Error.unexpected_error.is_shown())

        w.on_exception(OSError("disk full"))
        self.assertTrue(w.Error.unexpected_error.is_shown())
        self.assertEqual(
            "Embedding error: disk full",
            str(w.Error.unexpected_error),
        )

    def test_embedder_model_download_and_remove(self):
        """
        The EmbedderModel adapter reports the model's cache state and
        forwards download/removal to the underlying model class.
        """
        model_cls = mock.Mock()
        model_cls.is_cached.return_value = False
        model = EmbedderModel("test-model", {
            "name": "Test Model", "is_local": True, "model": model_cls})
        self.assertTrue(model.is_local)
        self.assertTrue(model.can_download)
        self.assertFalse(model.is_downloaded())

        callback = mock.Mock()
        model.download(progress_callback=callback)
        model_cls.download_from_hf.assert_called_once_with(
            progress_callback=callback)

        model.remove()
        model_cls.remove_cached.assert_called_once_with()

        model_cls.is_cached.return_value = True
        self.assertTrue(model.is_downloaded())

        # a remote model needs no local files
        remote = EmbedderModel("remote-model", {"name": "Remote"})
        self.assertFalse(remote.is_local)
        self.assertFalse(remote.can_download)
        self.assertTrue(remote.is_downloaded())

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.run_embedding")
    def test_changing_image_attribute_reruns(self, run_mock):
        """
        Choosing a different image attribute in the dropdown re-runs the
        embedding with the newly selected column.
        """
        w = self.widget
        table = two_image_attr_table()
        run_mock.return_value = Result(
            embedding=table, skip_images=None, num_skipped=0)

        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 1)
        self.assertIs(run_mock.call_args[0][1], table.domain.metas[0])

        # simulate the user picking the second attribute
        w.cb_image_attr.setCurrentIndex(1)
        w.cb_image_attr.activated[int].emit(1)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(w.cb_image_attr_current_id, 1)
        self.assertIs(run_mock.call_args[0][1], table.domain.metas[1])

        # re-selecting the same attribute does not re-run the embedding
        w.cb_image_attr.activated[int].emit(1)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.run_embedding")
    def test_download_finished_resumes_embedding(self, run_mock):
        """
        When a model download finishes, a pending embedding is re-issued;
        without input data nothing is started.
        """
        w = self.widget
        table = load_images()
        run_mock.return_value = Result(
            embedding=table, skip_images=None, num_skipped=0)

        # no input data: a finished download must not start an embedding
        w.embedder_cards.card_at(0).downloadFinished.emit(True, "")
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 0)

        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 1)

        # a finished download re-issues the embedding
        w.embedder_cards.active_card().downloadFinished.emit(True, "")
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)

    def test_unknown_embedder(self):
        w = self.create_widget(OWImageEmbedding, stored_settings={
            "__version__": 3, "current_embedder": "unknown"})
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER_KEY)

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
        self.assertEqual(w.current_embedder, DEFAULT_EMBEDDER_KEY)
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
