import threading
import time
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
    EmbedderModel, ModelDownloadError, OWImageEmbedding, Result, run_embedding
from orangecontrib.imageanalytics.widgets.utils.modelcardlist import (
    STATUS_BUNDLED, STATUS_DOWNLOAD, STATUS_ERROR, STATUS_READY,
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


class FakeTaskState:
    """Minimal TaskState stand-in for testing run_embedding."""

    def __init__(self):
        self.interrupted = False
        self.progress = []
        self.statuses = []
        self.partial = None

    def is_interruption_requested(self):
        return self.interrupted

    def set_progress_value(self, value):
        self.progress.append(value)

    def set_status(self, text):
        self.statuses.append(text)

    def set_partial_result(self, value):
        self.partial = value


class StubEmbedderModel:
    """Minimal EmbedderModel stand-in for testing run_embedding."""

    key = "stub"

    def __init__(self, downloaded=False, download_error=None):
        self._downloaded = downloaded
        self.download_error = download_error
        self.download_calls = 0

    def is_downloaded(self):
        return self._downloaded

    def download(self, progress_callback=None):
        self.download_calls += 1
        if self.download_error is not None:
            raise self.download_error
        if progress_callback is not None:
            progress_callback(50, 100)
        self._downloaded = True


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
        QTest.keyClick(cards.card_at(active + 2), Qt.Key_Return)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(cards.active_index(), active + 2)
        self.assertEqual(w.current_embedder, w.embedders[active + 2])
        self.assertEqual(run_mock.call_args[0][0].key, w.embedders[active + 2])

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
            run_mock.call_args[0][0].key, w.current_embedder)

        click_embedder_card(w, w.embedders.index(DEFAULT_EMBEDDER_KEY))
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(
            run_mock.call_args[0][0].key, DEFAULT_EMBEDDER_KEY)

        # clicking the already current model is a no-op
        click_embedder_card(w, w.embedders.index(DEFAULT_EMBEDDER_KEY))
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)

    def test_click_without_data(self):
        """
        Clicking a model with no data on the input does not crash
        and does not raise an error.
        """
        w = self.widget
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
        self.assertIs(run_mock.call_args[0][2], table.domain.metas[0])

        # simulate the user picking the second attribute
        w.cb_image_attr.setCurrentIndex(1)
        w.cb_image_attr.activated[int].emit(1)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(w.cb_image_attr_current_id, 1)
        self.assertIs(run_mock.call_args[0][2], table.domain.metas[1])

        # re-selecting the same attribute does not re-run the embedding
        w.cb_image_attr.activated[int].emit(1)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 2)

    @patch(
        "orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder")
    def test_run_embedding_downloads_before_embeds(self, embedder_cls):
        """
        An uncached model is downloaded first; the download progress and
        its completion are reported through the callbacks.
        """
        embedder_cls.return_value.return_value = (np.zeros((2, 4)), None, 0)
        model = StubEmbedderModel()
        state = FakeTaskState()
        progress = []
        finished = []
        result = run_embedding(
            model, None, None, state,
            download_progress=progress.append,
            download_finished=lambda: finished.append(True))
        self.assertEqual(model.download_calls, 1)
        self.assertEqual(progress, [50.0])
        self.assertEqual(finished, [True])
        # the download takes the first half of the overall progress
        self.assertIn(25.0, state.progress)
        self.assertEqual(result.embedding.shape[0], 2)

    @patch(
        "orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder")
    def test_run_embedding_skips_download_when_cached(self, embedder_cls):
        """
        A cached model is embedded without downloading; completion of the
        download phase is still reported.
        """
        embedder_cls.return_value.return_value = (np.zeros((1, 4)), None, 0)
        model = StubEmbedderModel(downloaded=True)
        finished = []
        run_embedding(
            model, None, None, FakeTaskState(),
            download_finished=lambda: finished.append(True))
        self.assertEqual(model.download_calls, 0)
        self.assertEqual(finished, [True])

    def test_run_embedding_interrupted_download(self):
        """
        An interruption request aborts a running download.
        """
        state = FakeTaskState()
        state.interrupted = True
        with self.assertRaises(InterruptedError):
            run_embedding(StubEmbedderModel(), None, None, state)

    def test_run_embedding_interrupted_cached_model(self):
        """
        An already interrupted task does not start embedding a cached
        model even when no download runs.
        """
        state = FakeTaskState()
        state.interrupted = True
        model = StubEmbedderModel(downloaded=True)
        with self.assertRaises(InterruptedError):
            run_embedding(model, None, None, state)
        self.assertEqual(model.download_calls, 0)

    def test_run_embedding_download_error(self):
        """
        A failing download raises ModelDownloadError.
        """
        model = StubEmbedderModel(download_error=OSError("boom"))
        with self.assertRaises(ModelDownloadError):
            run_embedding(model, None, None, FakeTaskState())

    def test_interrupted_download_resets_card(self):
        """
        An interrupted download leaves the card's progress state without
        an error message.
        """
        w = self.widget
        card = w.embedder_cards.active_card()
        card.begin_download()
        w.on_exception(InterruptedError("download interrupted"))
        self.assertFalse(card.is_downloading())
        self.assertFalse(w.Error.unexpected_error.is_shown())

    def test_download_failure_reported_on_card(self):
        """
        A failed model download is reported on the card and in an error
        message.
        """
        w = self.widget
        card = w.embedder_cards.active_card()
        card.begin_download()
        w.on_exception(ModelDownloadError("boom"))
        self.assertEqual(card.status(), STATUS_ERROR)
        self.assertTrue(w.Error.download_failed.is_shown())
        self.assertIn("boom", str(w.Error.download_failed))

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.is_downloaded", return_value=False)
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.download")
    def test_cancel_interrupts_running_download(self, download_mock, _):
        """
        The Cancel button interrupts a model download that is part of the
        embedding task, resets the card and shows no error.
        """
        w = self.widget
        # the bundled SqueezeNet has nothing to download; use a local model
        w.set_current_embedder(DEFAULT_EMBEDDER_KEY)
        card = w.embedder_cards.active_card()
        started = threading.Event()
        done = threading.Event()

        def slow_download(progress_callback=None):
            started.set()
            try:
                for i in range(500):
                    if progress_callback is not None:
                        # raises InterruptedError once cancel is requested
                        progress_callback(i, 1000)
                    time.sleep(0.01)
            finally:
                done.set()

        download_mock.side_effect = slow_download
        self.send_signal(w.Inputs.images, load_images())
        self.assertTrue(started.wait(10))
        self.assertTrue(card.is_downloading())
        w.cancel_button.click()
        self.wait_until_finished()
        self.assertTrue(done.wait(10))
        self.assertFalse(card.is_downloading())
        self.assertEqual(card.status(), STATUS_DOWNLOAD)
        self.assertFalse(w.Error.unexpected_error.is_shown())
        self.assertFalse(w.Error.download_failed.is_shown())

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.is_downloaded", return_value=False)
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.download")
    def test_new_data_during_download_resets_card(self, download_mock, _):
        """
        Replacing the input data during a download cancels the task and
        resets the card's progress state.
        """
        w = self.widget
        # the bundled SqueezeNet has nothing to download; use a local model
        w.set_current_embedder(DEFAULT_EMBEDDER_KEY)
        card = w.embedder_cards.active_card()
        started = threading.Event()
        done = threading.Event()

        def slow_download(progress_callback=None):
            started.set()
            try:
                for i in range(500):
                    if progress_callback is not None:
                        progress_callback(i, 1000)
                    time.sleep(0.01)
            finally:
                done.set()

        download_mock.side_effect = slow_download
        self.send_signal(w.Inputs.images, load_images())
        self.assertTrue(started.wait(10))
        self.assertTrue(card.is_downloading())
        self.send_signal(w.Inputs.images, None)
        self.assertTrue(done.wait(10))
        self.assertFalse(card.is_downloading())
        self.assertEqual(card.status(), STATUS_DOWNLOAD)

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.is_downloaded", return_value=False)
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder")
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.download")
    def test_switch_model_during_download_resets_old_card(
            self, download_mock, embedder_cls, _):
        """
        Switching to another model during a download aborts the old task
        and resets the old card's progress state.
        """
        w = self.widget
        # the bundled SqueezeNet has nothing to download; use a local model
        w.set_current_embedder(DEFAULT_EMBEDDER_KEY)
        table = load_images()
        embedder_cls.return_value.return_value = (table, None, 0)
        old_card = w.embedder_cards.active_card()
        old_key = w.current_embedder
        started = threading.Event()
        second_started = threading.Event()
        calls = 0

        def download(progress_callback=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                for i in range(500):
                    if progress_callback is not None:
                        progress_callback(i, 1000)
                    time.sleep(0.01)
            else:
                second_started.set()
                if progress_callback is not None:
                    progress_callback(1, 1)

        download_mock.side_effect = download
        self.send_signal(w.Inputs.images, table)
        self.assertTrue(started.wait(10))
        new_key = "inceptionnext_tiny-local"
        self.assertNotEqual(old_key, new_key)
        w.set_current_embedder(new_key)
        self.assertFalse(old_card.is_downloading())
        self.assertEqual(old_card.status(), STATUS_DOWNLOAD)
        self.assertTrue(second_started.wait(10))
        self.wait_until_finished()
        new_card = w.embedder_cards.active_card()
        self.assertEqual(new_card.key(), new_key)
        self.assertFalse(new_card.is_downloading())

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.is_downloaded")
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.ImageEmbedder")
    def test_cached_after_begin_download_resets_card(
            self, embedder_cls, is_downloaded_mock):
        """
        If the model becomes cached between commit and the worker's own
        check, the card still leaves the progress state.
        """
        w = self.widget
        # the bundled SqueezeNet has nothing to download; use a local model
        w.set_current_embedder(DEFAULT_EMBEDDER_KEY)
        table = load_images()
        embedder_cls.return_value.return_value = (table, None, 0)
        # commit sees not cached; _ensure_downloaded and refresh see cached
        calls = iter([False])
        is_downloaded_mock.side_effect = lambda: next(calls, True)
        card = w.embedder_cards.active_card()
        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertFalse(card.is_downloading())
        self.assertEqual(card.status(), STATUS_READY)
        self.assertFalse(w.Error.unexpected_error.is_shown())
        self.assertFalse(w.Error.download_failed.is_shown())

    @patch("orangecontrib.imageanalytics.widgets.owimageembedding."
           "EmbedderModel.is_downloaded", return_value=False)
    @patch("orangecontrib.imageanalytics.widgets.owimageembedding.run_embedding")
    def test_retry_targets_failed_card_model(self, run_mock, _):
        """
        Activating the retry button on a failed card retries that card's
        model, not whichever model happens to be active.
        """
        w = self.widget
        table = load_images()
        run_mock.return_value = Result(
            embedding=table, skip_images=None, num_skipped=0)
        self.send_signal(w.Inputs.images, table)
        self.wait_until_finished()
        self.assertEqual(run_mock.call_count, 1)
        run_mock.reset_mock()

        other_key = "inceptionnext_tiny-local"
        other_card = w.embedder_cards.card_for_key(other_key)
        other_card.begin_download()
        other_card.download_failed("boom")
        w.Error.download_failed("boom")
        other_card._retry_button.click()
        self.wait_until_finished()
        self.assertEqual(w.current_embedder, other_key)
        self.assertEqual(run_mock.call_count, 1)
        self.assertEqual(run_mock.call_args[0][0].key, other_key)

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
