import unittest
from unittest.mock import patch

from AnyQt.QtCore import QEvent, QPoint, Qt
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QApplication

from Orange.widgets.tests.base import GuiTest

from orangecontrib.imageanalytics.widgets.utils import modelcardlist
from orangecontrib.imageanalytics.widgets.utils.modelcardlist import (
    Model, ModelCardList, StatusWidget, STATUS_BUNDLED, STATUS_DOWNLOAD,
    STATUS_ERROR, STATUS_PROGRESS, STATUS_READY, STATUS_REMOTE,
)


class FakeModel(Model):
    """
    A model with in-memory state, used to test the card list without
    touching the network or the file system.
    """

    def __init__(self, key="m", is_local=False, can_download=False,
                 downloaded=False, **meta):
        super().__init__(key)
        self.name = meta.pop("name", key)
        self.year = meta.pop("year", None)
        self.size = meta.pop("size", None)
        self.dims = meta.pop("dims", None)
        self.use = meta.pop("use", "")
        self.download_mb = meta.pop("download_mb", None)
        self.is_local = is_local
        self.can_download = can_download
        self.can_delete = can_download
        self.downloaded = downloaded
        self.download_calls = 0
        self.remove_calls = 0

    def is_downloaded(self):
        return not self.is_local or self.downloaded

    def download(self, progress_callback=None):
        self.download_calls += 1
        if progress_callback is not None:
            progress_callback(1, 1)
        self.downloaded = True

    def remove(self):
        self.remove_calls += 1
        self.downloaded = False


class TestModelCardList(GuiTest):
    def make_list(self, *models):
        view = ModelCardList()
        for model in models:
            view.add_model(model)
        self.addCleanup(view.deleteLater)
        return view

    def focused_index(self, view):
        """Return the index of the card that currently has the focus
        (the current card), or -1 if none is focused."""
        focused = view.focusWidget()
        for i in range(view.count()):
            if view.card_at(i) is focused:
                return i
        return -1

    def test_status_pages(self):
        """
        Remote, bundled, downloadable and downloaded models show the
        corresponding status pages.
        """
        view = self.make_list(
            FakeModel("remote"),
            FakeModel("bundled", is_local=True),
            FakeModel("download", is_local=True, can_download=True),
            FakeModel("ready", is_local=True, can_download=True,
                      downloaded=True),
        )
        self.assertEqual(
            [view.card_at(i).status() for i in range(view.count())],
            [STATUS_REMOTE, STATUS_BUNDLED, STATUS_DOWNLOAD, STATUS_READY])

    def test_meta_line_shows_year_size_and_dims(self):
        """
        The card's meta line shows the publication year, the number of
        parameters and the embedding dimensions; missing values are
        omitted.
        """
        view = self.make_list(
            FakeModel("full", year=2016, size="23.8 M", dims=2048),
            FakeModel("partial", year=2022, dims=768),
            FakeModel("empty"),
        )
        self.assertEqual(
            view.card_at(0)._meta_text(), "2016 · 23.8 M params · 2048 dims")
        self.assertEqual(view.card_at(1)._meta_text(), "2022 · 768 dims")
        self.assertEqual(view.card_at(2)._meta_text(), "—")

    def test_status_tooltips(self):
        """
        A downloadable card's tooltip reports the approximate download
        size; a bundled model is marked as included with the add-on.
        """
        view = self.make_list(
            FakeModel("dl", is_local=True, can_download=True, download_mb=48),
            FakeModel("bundled", is_local=True),
        )
        self.assertEqual(view.card_at(0).toolTip(),
                         "Downloads ≈48 MB on first use")
        self.assertEqual(view.card_at(1).toolTip(), "Included with the add-on")

    def test_activation_does_not_download(self):
        """
        Activating a card only reports the activation; downloads are
        driven by the owning widget's task.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        QTest.mouseClick(view.card_at(0), Qt.LeftButton)
        self.assertEqual(model.download_calls, 0)
        self.assertEqual(view.card_at(0).status(), STATUS_DOWNLOAD)

    def test_download_progress_api(self):
        """
        begin_download/set_progress drive the progress page; end_download
        returns to the status matching the cache state.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        card = view.card_at(0)
        card.begin_download()
        self.assertTrue(card.is_downloading())
        self.assertEqual(card.status(), STATUS_PROGRESS)
        card.set_progress(42)
        self.assertEqual(card._progress_bar.value(), 42)
        card.end_download()
        self.assertFalse(card.is_downloading())
        # not downloaded yet: back to the download indicator
        self.assertEqual(card.status(), STATUS_DOWNLOAD)
        model.downloaded = True
        card.begin_download()
        card.end_download()
        self.assertEqual(card.status(), STATUS_READY)

    def test_refresh_status_keeps_progress_while_downloading(self):
        """
        refresh_statuses must not clobber the progress page of a running
        download.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        card = view.card_at(0)
        card.begin_download()
        self.assertEqual(card.status(), STATUS_PROGRESS)
        view.refresh_statuses()
        self.assertEqual(card.status(), STATUS_PROGRESS)

    def test_color_scheme_change_recomputes_card_styles(self):
        """
        A color scheme change recomputes the baked-in card styles;
        cached icons remain valid across color schemes.
        """
        view = self.make_list(FakeModel("m", is_local=True, can_download=True))
        card = view.card_at(0)
        with patch.object(card, "_update_style",
                          wraps=card._update_style) as update:
            QApplication.sendEvent(view, QEvent(QEvent.PaletteChange))
            # the restyle is deferred via a zero-timer
            QApplication.processEvents()
        # at least once: the widget may receive several palette events
        self.assertGreaterEqual(update.call_count, 1)
        self.assertFalse(card._delete_button.icon().isNull())

    def test_download_failure_shows_error_and_retry(self):
        """
        download_failed ends in the error state; the retry button emits
        retryRequested.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        card = view.card_at(0)
        card.begin_download()
        card.download_failed("boom")
        self.assertFalse(card.is_downloading())
        self.assertEqual(card.status(), STATUS_ERROR)
        self.assertIn("boom", card._error_status._text_label.text())
        retries = []
        card.retryRequested.connect(retries.append)
        QTest.mouseClick(card._retry_button, Qt.LeftButton)
        self.assertEqual(retries, ["m"])
        self.assertIs(view.card_for_key("m"), card)
        self.assertIsNone(view.card_for_key("missing"))

    def test_delete(self):
        """
        Deleting removes the model files and the card switches back to
        the download state.
        """
        model = FakeModel("m", is_local=True, can_download=True,
                          downloaded=True)
        view = self.make_list(model)
        card = view.card_at(0)
        self.assertEqual(card.status(), STATUS_READY)
        card.delete_model()
        self.assertEqual(model.remove_calls, 1)
        self.assertEqual(card.status(), STATUS_DOWNLOAD)

    def test_delete_unavailable_for_active_card(self):
        """
        The delete button is unavailable on the active card because its
        model is the one in use; merely being current does not block
        deleting and activating another card re-enables it.
        """
        current = FakeModel("a", is_local=True, can_download=True,
                           downloaded=True)
        other = FakeModel("b", is_local=True, can_download=True,
                          downloaded=True)
        view = self.make_list(current, other)
        card = self.focus_card(view)
        self.assertEqual(card.status(), STATUS_READY)
        # merely being current does not block deleting the model files
        self.assertTrue(card._delete_button.isEnabled())
        view.set_active_index(0)
        self.assertFalse(card._delete_button.isEnabled())
        view.set_active_index(1)
        self.assertTrue(card._delete_button.isEnabled())

    def focus_card(self, view, index=0):
        """Give the card at ``index`` the focus and return it."""
        card = view.card_at(index)
        card.setFocus()
        self.assertIs(view.focusWidget(), card)
        return card

    def show_and_focus_card(self, view, index=0):
        """Show the list in an active window and focus a card.

        Only tests that exercise keyboard shortcuts need this.
        """
        view.resize(480, 300)
        view.show()
        QTest.qWaitForWindowActive(view)
        return self.focus_card(view, index)

    def test_delete_key(self):
        """
        The Del key deletes the model of a focused card, just like
        clicking its delete button, even when other downloaded cards have
        the same shortcut.
        """
        models = [FakeModel(f"m{i}", is_local=True, can_download=True,
                            downloaded=True) for i in range(3)]
        view = self.make_list(*models)
        card = self.show_and_focus_card(view, index=1)
        self.assertEqual(card.status(), STATUS_READY)
        QTest.keyClick(card, Qt.Key_Delete)
        self.assertEqual([m.remove_calls for m in models], [0, 1, 0])
        self.assertEqual(card.status(), STATUS_DOWNLOAD)
        self.assertEqual(view.card_at(0).status(), STATUS_READY)
        self.assertEqual(view.card_at(2).status(), STATUS_READY)

    def test_delete_key_blocked_on_active_card(self):
        """
        The Del key does not delete the model of the active card, just
        like its disabled delete button.
        """
        models = [FakeModel(f"m{i}", is_local=True, can_download=True,
                            downloaded=True) for i in range(3)]
        view = self.make_list(*models)
        card = self.show_and_focus_card(view, index=1)
        view.set_active_index(1)
        self.assertFalse(card._delete_shortcut.isEnabled())
        QTest.keyClick(card, Qt.Key_Delete)
        self.assertEqual([m.remove_calls for m in models], [0, 0, 0])
        self.assertEqual(card.status(), STATUS_READY)

    def test_delete_key_noop_for_non_deletable_model(self):
        """
        The Del key does nothing for models that cannot be deleted.
        """
        models = [
            FakeModel("bundled", is_local=True, can_download=False,
                      downloaded=True),
            FakeModel("downloadable", is_local=True, can_download=True,
                      downloaded=True),
        ]
        view = self.make_list(*models)
        card = self.show_and_focus_card(view, index=0)
        self.assertFalse(card._delete_shortcut.isEnabled())
        QTest.keyClick(card, Qt.Key_Delete)
        self.assertEqual([m.remove_calls for m in models], [0, 0])

    def test_delete_shortcut_disabled_while_downloading(self):
        """
        The Del shortcut is disabled while a download is in flight and
        re-enabled once the model is downloaded.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        card = view.card_at(0)
        card.begin_download()
        self.assertEqual(card.status(), STATUS_PROGRESS)
        self.assertFalse(card._delete_shortcut.isEnabled())
        model.downloaded = True
        card.end_download()
        self.assertEqual(card.status(), STATUS_READY)
        self.assertTrue(card._delete_shortcut.isEnabled())

    def test_delete_shortcut_disabled_before_download(self):
        """
        The Del shortcut is disabled until the model files are downloaded.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        card = self.show_and_focus_card(view)
        self.assertEqual(card.status(), STATUS_DOWNLOAD)
        self.assertFalse(card._delete_shortcut.isEnabled())
        QTest.keyClick(card, Qt.Key_Delete)
        self.assertEqual(model.remove_calls, 0)
        self.assertEqual(card.status(), STATUS_DOWNLOAD)

    def test_delete_model_ignores_disallowed_calls(self):
        """
        Direct calls to delete_model do not delete the active model or
        models that are not downloaded.
        """
        models = [
            FakeModel("active", is_local=True, can_download=True,
                      downloaded=True),
            FakeModel("not_downloaded", is_local=True, can_download=True),
        ]
        view = self.make_list(*models)
        view.set_active_index(0)
        view.card_at(0).delete_model()
        view.card_at(1).delete_model()
        self.assertEqual([m.remove_calls for m in models], [0, 0])
        self.assertEqual(view.card_at(0).status(), STATUS_READY)
        self.assertEqual(view.card_at(1).status(), STATUS_DOWNLOAD)

    def test_active_and_current_styles(self):
        """
        The active card is shown with a tinted background, while the
        current card is highlighted through the widget's focus state.
        """
        view = self.make_list(FakeModel("a"), FakeModel("b"))
        card = self.focus_card(view)
        other = view.card_at(1)
        self.assertEqual(card._stylesheet, "")

        # merely current: focused, no background tint
        self.assertIs(view.focusWidget(), card)
        self.assertNotIn("background-color", card._stylesheet)

        # active: tinted background on top of the focus highlight
        view.set_active_index(0)
        self.assertIn("background-color", card._stylesheet)
        self.assertIs(view.focusWidget(), card)

        # active without being current keeps the tint but loses focus
        other.setFocus()
        self.assertIn("background-color", card._stylesheet)
        # the newly current card gets the focus highlight, no tint
        self.assertIs(view.focusWidget(), other)
        self.assertNotIn("background-color", other._stylesheet)

    def test_active_index_api(self):
        """
        set_active_index updates the active card, emits the signal and
        exposes the active card.
        """
        first = FakeModel("a")
        second = FakeModel("b")
        view = self.make_list(first, second)
        emitted = []
        view.activeIndexChanged.connect(emitted.append)
        self.assertEqual(view.active_index(), -1)
        self.assertIsNone(view.active_card())
        view.set_active_index(1)
        self.assertEqual(view.active_index(), 1)
        self.assertIs(view.active_card(), view.card_at(1))
        self.assertEqual(emitted, [1])
        # setting the same active card again is a no-op
        view.set_active_index(1)
        self.assertEqual(emitted, [1])

    def test_keyboard_navigation(self):
        """
        Up/Down arrow keys move the current card between the cards.
        """
        view = self.make_list(*(FakeModel(f"k{i}") for i in range(3)))
        card = self.focus_card(view)
        QTest.keyClick(card, Qt.Key_Down)
        self.assertEqual(self.focused_index(view), 1)
        QTest.keyClick(view.card_at(1), Qt.Key_Up)
        self.assertEqual(self.focused_index(view), 0)

    def test_keyboard_activation(self):
        """
        Enter/Space on a focused card activates it (mere navigation
        does not); activation itself does not download anything.
        """
        first = FakeModel("a", is_local=True, can_download=True)
        second = FakeModel("b", is_local=True, can_download=True)
        view = self.make_list(first, second)
        card = self.focus_card(view)
        QTest.keyClick(card, Qt.Key_Return)
        self.assertIs(view.focusWidget(), card)
        # Space activates the next card as well
        other = self.focus_card(view, 1)
        QTest.keyClick(other, Qt.Key_Space)
        self.assertIs(view.focusWidget(), other)
        self.assertEqual(first.download_calls, 0)
        self.assertEqual(second.download_calls, 0)

    def test_activated_signal(self):
        """
        The list emits `activated` only for explicit activation (mouse
        click, Enter/Space), not for keyboard navigation.
        """
        view = self.make_list(FakeModel("a"), FakeModel("b"))
        activated = []
        view.activated.connect(activated.append)
        # navigation only moves the current card
        QTest.keyClick(view.card_at(0), Qt.Key_Down)
        QTest.keyClick(view.card_at(1), Qt.Key_PageUp)
        QTest.keyClick(view.card_at(0), Qt.Key_Home)
        QTest.keyClick(view.card_at(0), Qt.Key_End)
        self.assertEqual(activated, [])

        # Enter/Space and mouse clicks activate
        QTest.keyClick(view.card_at(1), Qt.Key_Return)
        self.assertEqual(activated, [1])
        QTest.keyClick(view.card_at(1), Qt.Key_Space)
        self.assertEqual(activated, [1, 1])
        QTest.mouseClick(view.card_at(0), Qt.LeftButton)
        self.assertEqual(activated, [1, 1, 0])

    def test_page_home_end_navigation(self):
        """
        PageUp/PageDown move the current card by about a viewport and
        Home/End jump to the first/last card.
        """
        view = self.make_list(*(FakeModel(f"k{i}") for i in range(5)))
        card = self.focus_card(view, 0)
        # End jumps to the last card
        QTest.keyClick(card, Qt.Key_End)
        self.assertEqual(self.focused_index(view), 4)
        # PageUp moves up from the current card
        QTest.keyClick(view.card_at(4), Qt.Key_PageUp)
        self.assertLess(self.focused_index(view), 4)
        current = self.focused_index(view)
        # PageDown moves down from the current card
        QTest.keyClick(view.card_at(current), Qt.Key_PageDown)
        self.assertGreater(self.focused_index(view), current)
        # Home jumps back to the first card
        QTest.keyClick(view.card_at(self.focused_index(view)), Qt.Key_Home)
        self.assertEqual(self.focused_index(view), 0)

    def test_press_and_drag_outside_cancels_activation(self):
        """
        Pressing on a card and releasing the mouse outside of it does not
        activate (and therefore does not download) the model.
        """
        model = FakeModel("m", is_local=True, can_download=True)
        view = self.make_list(model)
        activated = []
        view.activated.connect(activated.append)
        view.resize(480, 300)
        view.grab()  # grab() forces the layout; the drag check needs geometry
        card = view.card_at(0)
        QTest.mousePress(card, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
        # release outside the card's rectangle
        QTest.mouseRelease(
            card, Qt.LeftButton, Qt.NoModifier,
            QPoint(card.width() + 50, card.height() + 50))
        self.assertEqual(activated, [])
        self.assertEqual(model.download_calls, 0)


class TestStatusWidget(GuiTest):
    def test_icon_and_text(self):
        """
        A status widget with an icon shows a rendered icon next to
        the text.
        """
        status = StatusWidget("Check.svg", "Downloaded", positive=True)
        self.assertEqual(status._text_label.text(), "Downloaded")
        self.assertIsNotNone(status._icon_widget)
        self.assertFalse(status._icon_widget.icon().isNull())

    def test_text_only(self):
        """
        A status widget without an icon has no icon widget and wraps
        long text when asked to.
        """
        status = StatusWidget(secondary=True, word_wrap=True)
        self.assertIsNone(status._icon_widget)
        self.assertTrue(status._text_label.wordWrap())

    def test_set_text(self):
        status = StatusWidget()
        status.set_text("Download failed: boom")
        self.assertEqual(status._text_label.text(), "Download failed: boom")

    def test_positive_and_secondary_styles(self):
        """
        Positive text gets the success color; secondary text is dimmed
        with an rgba stylesheet.
        """
        positive = StatusWidget("Check.svg", "Ready", positive=True)
        self.assertIn(
            modelcardlist._POSITIVE_COLOR, positive._text_label.styleSheet())
        secondary = StatusWidget(text="Download", secondary=True)
        self.assertIn("rgba(", secondary._text_label.styleSheet())

if __name__ == "__main__":
    unittest.main()