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

"""Image implementation for Leica SCN files: the label cropped from the macro."""

import numpy as np
from tifffile import TiffPage

from opentile.file import OpenTileFile
from opentile.geometry import Size
from opentile.tiff_image_bases import StripedAssociatedImage


class LeicaScnLabelImage(StripedAssociatedImage):
    """Label cropped from the lower end of the tiled macro image.

    Leica SCN has no dedicated label image, but the macro spans the whole slide and so
    images the label at its far end. Unlike the single-frame macros of ndpi and argos,
    which can be cropped losslessly to an exact pixel column, this macro is tiled: the
    crop is therefore aligned down to a whole tile row and those tiles are joined to
    one frame. Aligning down means the label is never clipped, at the cost of some
    slide margin above it.
    """

    def __init__(self, page: TiffPage, file: OpenTileFile, crop_position: float):
        """
        Parameters
        ----------
        page: TiffPage
            The macro page to crop the label from.
        file: OpenTileFile
            File to read data from.
        crop_position: float
            Top edge of the label as a fraction of the macro height; the label spans
            from here to the bottom. Rounded down to a whole tile row.
        """
        self._crop_position = crop_position
        super().__init__(page, file)

    def _read_image_size(self) -> Size:
        page = self._page
        self._tile_row_offset = (
            int(page.imagelength * self._crop_position) // page.tilelength
        )
        return Size(
            page.imagewidth,
            page.imagelength - self._tile_row_offset * page.tilelength,
        )

    def _decode_page(self) -> np.ndarray:
        top = self._tile_row_offset * self._page.tilelength
        return super()._decode_page()[top:]
