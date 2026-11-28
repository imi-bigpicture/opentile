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

"""Images served as one tile covering the whole image, and what that tile holds."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from tifffile import COMPRESSION

from opentile.file import OpenTileFile
from opentile.tiff_image_bases import BaseTiffImage, StripedAssociatedImage

RGB = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)


def write_page(path: Path, data: np.ndarray = RGB, **options: Any) -> Path:
    tifffile.imwrite(path, data, **{"photometric": "rgb", **options})
    return path


@pytest.mark.unittest
class TestSingleTileImages:
    @pytest.mark.parametrize("image_type", [StripedAssociatedImage])
    def test_several_lzw_strips_are_served_decoded(
        self, tmp_path: Path, image_type: type[BaseTiffImage]
    ):
        # Arrange
        path = write_page(tmp_path / "lzw.tif", compression="lzw", rowsperstrip=8)

        with OpenTileFile(path) as file:
            image = image_type(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert tile == RGB.tobytes()
            assert list(image.get_all_tiles(raw=True)) == [tile]

    @pytest.mark.parametrize("image_type", [StripedAssociatedImage])
    def test_single_lzw_strip_is_served_as_stored(
        self, tmp_path: Path, image_type: type[BaseTiffImage]
    ):
        # Arrange
        path = write_page(tmp_path / "lzw.tif", compression="lzw", rowsperstrip=48)

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = image_type(page, file)
            stored = file.read(page.dataoffsets[0], page.databytecounts[0])

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.LZW
            assert tile == stored
