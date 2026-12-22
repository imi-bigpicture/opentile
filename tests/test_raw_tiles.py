#    Copyright 2026 SECTRA AB
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""`get_all_tiles(raw=True)`: the stored tiles of natively tiled images."""

from itertools import islice
from pathlib import Path

import pytest

from opentile import OpenTile
from opentile.tiff_image_bases import NativeTiledTiffImage
from tests.filepaths import (
    argos_file_path,
    huron_file_path,
    mikroscan_file_path,
    motic_file_path,
    ndpi_file_path,
    ndpi_jpegxr_file_path,
    qptiff_file_path,
    qptiff_fluorescence_file_path,
    svs_file_path,
    ventana_file_path,
)


@pytest.mark.unittest
class TestRawTiles:
    @pytest.mark.parametrize(
        "file_path",
        [
            argos_file_path,
            huron_file_path,
            mikroscan_file_path,
            motic_file_path,
            ndpi_file_path,
            ndpi_jpegxr_file_path,
            qptiff_file_path,
            qptiff_fluorescence_file_path,
            svs_file_path,
            ventana_file_path,
        ],
    )
    def test_raw_is_ignored_for_images_not_natively_tiled(self, file_path: Path):
        # Arrange
        if not file_path.exists():
            pytest.skip(f"{file_path} test file not found, skipping")
        with OpenTile.open(file_path, 512) as tiler:
            images = [
                image
                for image in [
                    *tiler.levels,
                    *tiler.labels,
                    *tiler.overviews,
                    *tiler.thumbnails,
                ]
                if not isinstance(image, NativeTiledTiffImage)
            ]
            assert images

            for image in images:
                # Act
                raw = list(islice(image.get_all_tiles(raw=True), 3))

                # Assert
                assert raw == list(islice(image.get_all_tiles(), 3)), image
