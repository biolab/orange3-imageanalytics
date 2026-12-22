import logging
import unittest
from os import path
from os.path import dirname, join
from unittest.mock import patch, MagicMock

import numpy as np

from Orange.data import Domain, StringVariable, Table
from orangecontrib.imageanalytics.image_embedder import (
    ImageEmbedder, MODELS, DEFAULT_EMBEDDER, REMOVED_EMBEDDERS
)

_EXAMPLE_IMAGE_JPG = join(dirname(__file__), "test_images", "example_image_0.jpg")
_EXAMPLE_IMAGE_TIFF = join(dirname(__file__), "test_images", "example_image_1.tiff")
_EXAMPLE_IMAGE_GRAYSCALE = join(dirname(__file__), "test_images", "example_image_2.png")


class ModelsTest(unittest.TestCase):
    def test_models(self):
        self.assertIn(DEFAULT_EMBEDDER, MODELS)
        for key, info in MODELS.items():
            for field in ("name", "description", "use", "year", "size",
                          "dims", "download", "target_image_size", "model"):
                self.assertIn(field, info, key)
            self.assertTrue(info["is_local"])
        self.assertEqual([info["order"] for info in MODELS.values()],
                         list(range(len(MODELS))))

    def test_removed_embedders(self):
        for key, (_, replacement) in REMOVED_EMBEDDERS.items():
            self.assertNotIn(key, MODELS)
            self.assertIn(replacement, MODELS)

    def test_default(self):
        self.assertEqual(ImageEmbedder().model, DEFAULT_EMBEDDER)

    def test_download(self):
        model = MagicMock()
        model.is_cached.return_value = False
        with patch.dict(MODELS[DEFAULT_EMBEDDER], model=model):
            embedder = ImageEmbedder()
            self.assertFalse(embedder.is_cached())
            callback = MagicMock()
            embedder.download(progress_callback=callback)
            model.download_from_hf.assert_called_once_with(
                progress_callback=callback)

            model.reset_mock()
            model.is_cached.return_value = True
            embedder.download()
            model.download_from_hf.assert_not_called()


class ImageEmbedderTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.embedder_local = ImageEmbedder(model="squeezenet",)
        self.embedder_local.clear_cache()
        self.single_example = [_EXAMPLE_IMAGE_JPG]

        str_var = StringVariable("Image")
        str_var.attributes["origin"] = path.dirname(path.abspath(__file__))
        self.data_table = Table.from_numpy(
            Domain([], [], metas=[str_var]),
            np.empty((3, 0)),
            np.empty((3, 0)),
            metas=np.array(
                [
                    [_EXAMPLE_IMAGE_JPG],
                    [_EXAMPLE_IMAGE_TIFF],
                    [_EXAMPLE_IMAGE_GRAYSCALE],
                ]
            ),
        )

    def tearDown(self):
        self.embedder_local.clear_cache()
        logging.disable(logging.NOTSET)

    def test_with_statement(self):
        with self.embedder_local as embedder:
            emb_ = embedder(self.single_example)
            self.assertEqual(1, len(emb_))
            self.assertEqual(1000, len(emb_[0]))

    def test_with_non_existing_image(self):
        self.assertEqual(self.embedder_local(["/non_existing_image"]), [None])

    def test_successful_result_shape(self):
        more_examples = [_EXAMPLE_IMAGE_JPG for _ in range(5)]
        res = np.array(self.embedder_local(more_examples))
        self.assertEqual(res.shape, (5, 1000))

    def test_cache(self):
        self.embedder_local(self.single_example)
        self.assertEqual(
            len(self.embedder_local._embedder._cache._cache_dict), 1
        )

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            ImageEmbedder(model="invalid_model")
        with self.assertRaises(ValueError):
            ImageEmbedder(model="inception-v3")  # removed remote embedder

    def test_with_grayscale_image(self):
        res = self.embedder_local([_EXAMPLE_IMAGE_GRAYSCALE])
        self.assertTupleEqual((1, 1000), np.array(res).shape)

    def test_with_tiff_image(self):
        res = self.embedder_local([_EXAMPLE_IMAGE_TIFF])
        self.assertTupleEqual((1, 1000), np.array(res).shape)

    def test_table_online_data(self):
        data = Table("https://datasets.biolab.si/core/bone-healing.xlsx")
        emb, skipped, num_skiped = self.embedder_local(data, col="Image")

        self.assertIsNone(skipped)
        self.assertEqual(0, num_skiped)
        self.assertEqual(len(data), len(emb))
        self.assertTupleEqual((len(data), 1000), emb.X.shape)

    def test_table_local_data(self):
        emb, skipped, num_skiped = self.embedder_local(
            self.data_table, col="Image"
        )

        self.assertIsNone(skipped)
        self.assertEqual(0, num_skiped)
        self.assertEqual(len(self.data_table), len(emb))
        self.assertTupleEqual((len(self.data_table), 1000), emb.X.shape)

    def test_table_skip(self):
        data = self.data_table
        with data.unlocked():
            data.metas[0, 0] = "tralala"
        emb, skipped, num_skiped = self.embedder_local(data, col="Image")

        self.assertIsNotNone(skipped)
        self.assertEqual(1, num_skiped)
        self.assertEqual(len(data) - 1, len(emb))
        self.assertTupleEqual((len(data) - 1, 1000), emb.X.shape)

    def test_table_missing_data_beginning(self):
        """
        Test with data that have missing data
        """
        data = self.data_table
        with data.unlocked():
            data.metas[0, 0] = data.domain.metas[0].Unknown
        emb, skipped, num_skiped = self.embedder_local(data, col="Image")

        self.assertIsNotNone(skipped)
        self.assertEqual(1, num_skiped)
        self.assertEqual(len(data) - 1, len(emb))
        self.assertTupleEqual((len(data) - 1, 1000), emb.X.shape)

    def test_table_missing_data_middle(self):
        """
        Test with data that have missing data
        """
        data = self.data_table
        with  data.unlocked():
            data.metas[1, 0] = data.domain.metas[0].Unknown
        emb, skipped, num_skiped = self.embedder_local(data, col="Image")

        self.assertIsNotNone(skipped)
        self.assertEqual(1, num_skiped)
        self.assertEqual(len(data) - 1, len(emb))
        self.assertTupleEqual((len(data) - 1, 1000), emb.X.shape)

    def test_bad_arguments(self):
        """
        Wrong arguments should raise TypeError
        """
        with self.assertRaises(AssertionError):
            self.embedder_local("abc")


if __name__ == "__main__":
    unittest.main()
