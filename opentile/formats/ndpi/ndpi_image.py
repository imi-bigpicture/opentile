#    Copyright 2021-2024 SECTRA AB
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

"""Image implementations for ndpi files."""

from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Optional

import numpy as np
from imagecodecs import jpeg_decode
from tifffile import COMPRESSION, RESUNIT, TiffPage

from opentile.cache import lru_cached_method
from opentile.file import OpenTileFile
from opentile.frame_cropped_image import CroppedTiledImage, OneFrameImage
from opentile.geometry import Point, Region, Size, SizeMm
from opentile.jpeg import Jpeg
from opentile.tiff_image import AssociatedTiffImage
from opentile.tiff_image_bases import BaseTiffImage, OverlappingLevelTiffImage
from opentile.tile_crop import FrameCrops
from opentile.tile_overlap import TileOverlap


class NdpiPageParser:
    """Parses metadata from an ndpi ``TiffPage``, shared by the ndpi image classes."""

    def __init__(self, page: TiffPage):
        """Parse metadata from an ndpi page.

        Parameters
        ----------
        page: TiffPage
            Ndpi TiffPage to parse metadata from.
        """
        self._page = page

    @property
    def focal_plane(self) -> float:
        """The focal plane (um) from the ndpi ``ZOffsetFromSlideCenter`` tag (nm), or
        0.0 if absent."""
        try:
            assert isinstance(self._page.ndpi_tags, dict)
            return self._page.ndpi_tags["ZOffsetFromSlideCenter"] / 1000.0
        except (KeyError, AssertionError):
            return 0.0

    @property
    def mpp(self) -> SizeMm:
        """The pixel spacing (um/pixel) from the page resolution tags."""
        x_resolution = self._page.tags["XResolution"].value[0]
        y_resolution = self._page.tags["YResolution"].value[0]
        resolution_unit = self._page.tags["ResolutionUnit"].value
        if resolution_unit != RESUNIT.CENTIMETER:
            raise ValueError("Unknown resolution unit")
        # 10*1000 um per cm
        return SizeMm(10 * 1000 / x_resolution, 10 * 1000 / y_resolution)


class NdpiImage(BaseTiffImage):
    def __init__(self, page: TiffPage, file: OpenTileFile):
        """Ndpi image that should not be tiled (e.g. overview or label). Jpeg data is
        served as-is; other codecs (e.g. JPEG XR) are decoded via the page.

        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        """
        super().__init__(page, file)
        parser = NdpiPageParser(page)
        self._focal_plane = parser.focal_plane
        self._mpp = parser.mpp

    @property
    def _is_jpeg(self) -> bool:
        return self._page.compression == COMPRESSION.JPEG

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._page}, {self._file}"

    @property
    def focal_plane(self) -> float:
        return self._focal_plane

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @cached_property
    def mcu(self) -> Size:
        """Return mcu size of image."""
        return Jpeg.get_mcu(self._read_frame(0))


class NdpiAssociatedImage(NdpiImage, AssociatedTiffImage):
    """Base for the non-tiled ndpi associated images (overview, label). Served as a
    single frame: jpeg data as-is, other codecs (e.g. JPEG XR) decoded via the page."""

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        # Decoded generically (jpeg or, e.g., JPEG XR via the page).
        return None

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        if tile_position != (0, 0):
            raise ValueError("Non-tiled image, expected tile_position (0, 0)")
        return self._read_frame(0)

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        if self._is_jpeg:
            return jpeg_decode(self.get_tile(tile_position))
        return self._decode_frame()

    def _decode_frame(self) -> np.ndarray:
        """Decode the single stored frame via the page codec (for non-jpeg codecs)."""
        data, _, _ = self._page.decode(self._read_frame(0), 0)
        assert isinstance(data, np.ndarray)
        return data.squeeze((0, 3) if self.samples_per_pixel == 1 else 0)


class NdpiOverviewImage(NdpiAssociatedImage):
    pass


class NdpiLabelImage(NdpiAssociatedImage):
    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        crop: tuple[float, float],
    ):
        """Ndpi image that should be cropped (e.g. overview or label).
        Image data is assumed to be jpeg.

        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        crop: Tuple[float, float]
            Crop start and end in x-direction relative to image width.
        """
        self._crop = crop
        super().__init__(page, file)

    def _read_image_size(self) -> Size:
        crop_from = self._calculate_crop(self._crop[0])
        crop_to = self._calculate_crop(self._crop[1])
        height = self._page.shape[0]
        self._crop_parameters = (crop_from, 0, crop_to - crop_from, height)
        return Size(crop_to - crop_from, height)

    @property
    def compression(self) -> COMPRESSION:
        # A jpeg label is losslessly cropped and stays jpeg. A non-jpeg (e.g. JPEG XR)
        # label is decoded and cropped in the pixel domain (re-encoding would add loss),
        # so the constructed label is uncompressed.
        if self._is_jpeg:
            return COMPRESSION.JPEG
        return COMPRESSION.NONE

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        if tile_position != (0, 0):
            raise ValueError("Non-tiled image, expected tile_position (0, 0)")
        if self._is_jpeg:
            # Lossless crop for jpeg codecs, so serve the cropped jpeg bytes.
            full_frame = super().get_tile(tile_position)
            return Jpeg.crop_multiple(full_frame, [self._crop_parameters])[0]
        # No lossless crop for non-jpeg codecs, so serve the cropped raw pixels.
        return self.get_decoded_tile(tile_position).tobytes()

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        if self._is_jpeg:
            return jpeg_decode(self.get_tile(tile_position))
        left, top, width, height = self._crop_parameters
        return self._decode_frame()[top : top + height, left : left + width]

    def _calculate_crop(self, crop: float) -> int:
        """Return pixel position for crop position. For jpeg it is rounded down to the
        closest mcu border so the crop stays lossless; other codecs are cropped exactly.

        Parameters
        ----------
        crop: float
            Crop parameter relative to image width.

        Returns
        ----------
        int
            Pixel position for crop.
        """
        width = self._page.shape[1]
        if not self._is_jpeg:
            return int(width * crop)
        return int(width * crop / self.mcu.width) * self.mcu.width


class NdpiOneFrameImage(OneFrameImage):
    """Ndpi level containing only one frame that should be tiled."""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        tile_size: Size,
    ):
        super().__init__(page, file, base_size, tile_size)
        parser = NdpiPageParser(page)
        self._focal_plane = parser.focal_plane
        self._mpp = parser.mpp


class NdpiStripedImage(CroppedTiledImage):
    """Class for a ndpi image containing stripes. Frames are constructed by
    concatenating multiple stripes, and from the frame one or more tiles can be
    produced by lossless cropping.
    """

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        tile_size: Size,
    ):
        """Ndpi image with striped image data.

        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of base level in pyramid.
        tile_size: Size
            Requested tile size.
        """
        super().__init__(page, file, base_size, tile_size)
        parser = NdpiPageParser(page)
        self._focal_plane = parser.focal_plane
        self._mpp = parser.mpp
        self._striped_size = Size(self._page.chunked[1], self._page.chunked[0])
        if self._page.jpegheader is None:
            raise ValueError("Missing jpeg header for striped ndpi image")
        self._jpeg_header = self._page.jpegheader

    @property
    def stripe_size(self) -> Size:
        """Size of stripes."""
        return self._file_frame_size

    @property
    def striped_size(self) -> Size:
        """Number of stripes in columns and rows."""
        return self._striped_size

    @property
    def jpeg_header(self) -> bytes:
        """Jpeg header in image."""
        return self._jpeg_header

    def _get_file_frame_size(self) -> Size:
        """Return size of stripes in file. For striped levels this is parsed
        from the jpeg header.

        Returns
        ----------
        Size
            The size of stripes in the file.
        """
        stripe_height, stripe_width, _ = self._page.chunks
        return Size(stripe_width, stripe_height)

    def _is_partial_frame(self, tile_position: Point) -> tuple[bool, bool]:
        """Return a tuple of bools, that are true if tile position is at the
        edge of the image in x or y.

        Parameters
        ----------
        tile_position: int
            Tile position (x or y) to check.

        Returns
        ----------
        Tuple[bool, bool]
            Tuple that is True if tile position x or y is at edge of image.
        """
        partial_x = (
            tile_position.x == (self.tiled_size.width - 1)
            and self.stripe_size.width < self.tile_size.width
        )
        partial_y = (
            tile_position.y == (self.tiled_size.height - 1)
            and self.stripe_size.height < self.tile_size.height
        )
        return partial_x, partial_y

    def _get_frame_size_for_tile(self, tile_position: Point) -> Size:
        """Return frame size used for creating tile at tile position.
        If tile is an edge tile, ensure that the frame does not extend beyond
        the image limits.

        Parameters
        ----------
        tile_position: Point
            Tile position for frame size calculation.

        Returns
        ----------
        Size
            Frame size to be used at tile position.
        """
        is_partial_x, is_partial_y = self._is_partial_frame(tile_position)
        if is_partial_x:
            width = (
                self.stripe_size.width * self.striped_size.width
                - tile_position.x * self.tile_size.width
            )
        else:
            width = self.frame_size.width

        if is_partial_y:
            height = (
                self.stripe_size.height * self.striped_size.height
                - tile_position.y * self.tile_size.height
            )
        else:
            height = self.frame_size.height
        return Size(width, height)

    def _read_crop_frames(
        self, all_frame_crops: Sequence[FrameCrops]
    ) -> Iterator[tuple[FrameCrops, bytes]]:
        """Yield each (frame crops, concatenated jpeg frame), reading the stripes
        for *all* frames in a single call. A single frame's stripes are
        scattered through the raster-ordered file, but the union over all frames
        forms contiguous runs, so the read can be coalesced.
        """
        crops_indices = [
            (
                frame_crops,
                self._stripe_indices(frame_crops.position, frame_crops.frame_size),
            )
            for frame_crops in all_frame_crops
        ]
        frame_indices = sorted(
            {index for _, indices in crops_indices for index in indices}
        )
        stripes = dict(zip(frame_indices, self._read_frames(frame_indices)))
        for frame_crops, indices in crops_indices:
            frame_stripes = (stripes[index] for index in indices)
            header = self._header(frame_crops.frame_size)
            frame = Jpeg.concatenate_fragments(frame_stripes, header)
            yield frame_crops, frame

    def _stripe_indices(self, position: Point, frame_size: Size) -> list[int]:
        """Return the stripe indices that make up the frame at position."""
        stripe_region = Region(
            (position * self.tile_size) // self.stripe_size,
            Size.max(frame_size // self.stripe_size, Size(1, 1)),
        )
        return [
            self._get_stripe_position_to_index(stripe_coordinate)
            for stripe_coordinate in stripe_region.iterate_all()
        ]

    @lru_cached_method()
    def _header(self, frame_size: Size) -> bytes:
        """Return the jpeg header manipulated for frame_size (cached)."""
        return Jpeg.manipulate_header(self.jpeg_header, frame_size)

    def _get_stripe_position_to_index(self, position: Point) -> int:
        """Return stripe index from position.

        Parameters
        ----------
        position: Point
            position of stripe to get index for.

        Returns
        ----------
        int
            Stripe index.
        """
        return position.x + position.y * self.striped_size.width


class NdpiJpegXrImage(OverlappingLevelTiffImage):
    """Ndpi level compressed with JPEG XR.

    A JPEG XR level's stored tiles do not form opentile's regular tile grid (see
    ``TiffImage.overlap``): each pyramid level uses a different native tile size and the
    coarsest level is stored as a single frame. The stored tiles are therefore exposed
    by their native grid position together with a ``TileOverlap`` that describes how to
    compose them into the level - the same mechanism used for the overlapping
    Trestle/Ventana formats. Here the stored tiles do not overlap, so the overlap is
    zero and composing is a plain stitch/re-tile: a consumer decodes the native tiles
    and stitches them into the regular grid. A single-frame level is exposed as one tile
    covering the whole level.

    The stored JPEG XR tiles are served as-is by ``get_tile`` (no re-encoding) and
    decoded on demand by ``get_decoded_tile``.
    """

    def __init__(
        self, page: TiffPage, file: OpenTileFile, base_mpp: SizeMm, scale: float
    ):
        """Ndpi level compressed with JPEG XR.

        Parameters
        ----------
        page: TiffPage
            TiffPage defining the level.
        file: OpenTileFile
            File to read data from.
        base_mpp: SizeMm
            Mpp (um/pixel) of the base level in the pyramid.
        scale: float
            Downsample of this level relative to the base level.
        """
        image_size = Size(page.imagewidth, page.imagelength)
        tile_size = (
            Size(page.tilewidth, page.tilelength) if page.is_tiled else image_size
        )
        # Native tiles do not overlap; they only need stitching into a regular tiling.
        overlap = TileOverlap.from_regular_grid(image_size, tile_size, Size(0, 0))
        super().__init__(page, file, base_mpp, scale, overlap)
        self._focal_plane = NdpiPageParser(page).focal_plane

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return [COMPRESSION.JPEGXR_NDPI]

    @property
    def focal_plane(self) -> float:
        return self._focal_plane
