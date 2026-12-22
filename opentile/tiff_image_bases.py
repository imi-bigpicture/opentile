#    Copyright 2021-2023 SECTRA AB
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

"""Shared image implementations.

Reading strategies (`BaseTiffImage` and friends) and the ready-made combinations of
a strategy with a role from `opentile.tiff_image` that formats instantiate.
"""

import math
import sys
from abc import ABCMeta
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray
from tifffile import (
    COMPRESSION,
    PHOTOMETRIC,
    PLANARCONFIG,
    TiffPage,
    TiffTags,
)
from upath import UPath

from opentile.exceptions import (
    NonDyadicPyramidLevelError,
    NonSupportedCompressionError,
    UnsupportedFileError,
)
from opentile.file import FrameReader, OpenTileFile
from opentile.geometry import Point, PointF, Region, Size, SizeMm
from opentile.jpeg import Jpeg, JpegConcatenateError, JpegInfo
from opentile.jpeg2000 import Jpeg2000, Jpeg2000Info
from opentile.tiff_image import (
    AssociatedTiffImage,
    LevelTiffImage,
    ThumbnailTiffImage,
    TiffImage,
)
from opentile.tile_byte_ranges import TileByteRanges
from opentile.tile_overlap import TileOverlap

# The byte order of the machine, as tifffile names that of a file.
_NATIVE_BYTE_ORDER = "<" if sys.byteorder == "little" else ">"


class BaseTiffImage(TiffImage):
    """Base class for reading tiles from TiffPage. Should be inherited to support
    different tiff formats.
    """

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        add_rgb_colorspace_fix: bool = False,
        tile_size: Optional[Size] = None,
    ):
        """Base class for reading tiles from TiffPage.

        Parameters
        ----------
        page: TiffPage
            TiffPage to get tiles from.
        file: OpenTileFile
            FileHandle for reading data.
        add_rgb_colorspace_fix: bool = False
            If to add color space fix for rgb image data.
        tile_size: Optional[Size] = None
            Size of the tiles to produce, for images that are re-tiled to a grid other
            than the one stored. Defaults to the stored tile size, or the image size
            for a non-tiled image.
        """
        if (
            self.supported_compressions is not None
            and page.compression not in self.supported_compressions
        ):
            raise NonSupportedCompressionError(
                f"Non-supported compression {page.compression}."
            )
        self._page = page
        self._file = file
        self._add_rgb_colorspace_fix = add_rgb_colorspace_fix
        self._image_size = self._read_image_size()
        if tile_size is not None:
            self._tile_size = tile_size
        elif self._page.is_tiled:
            self._tile_size = Size(self._page.tilewidth, self._page.tilelength)
        else:
            self._tile_size = self.image_size
        self._tiled_region = Region(position=Point(0, 0), size=self.tiled_size)

    def _read_image_size(self) -> Size:
        """Return the pixel size of the image, from the tiff tags. Called before any
        size-derived value, so an override also corrects those."""
        return Size(self._page.imagewidth, self._page.imagelength)

    def __str__(self) -> str:
        return f"{type(self).__name__} of page {self._page}"

    @property
    def filepath(self) -> UPath:
        return self._file.filepath

    @property
    def frame_reader(self) -> FrameReader:
        return self._file.frame_reader

    @property
    def suggested_minimum_chunk_size(self) -> int:
        return 1

    @property
    def compression(self) -> COMPRESSION:
        return COMPRESSION(self._page.compression)

    @property
    def _decodes_ycbcr_jpeg(self) -> bool:
        """True if the served pixels are decoded from YCbCr jpeg. Decoding converts
        them to RGB without subsampling, so the tags of the page do not describe
        them."""
        return (
            self.compression == COMPRESSION.NONE
            and self._page.compression == COMPRESSION.JPEG
            and self._page.photometric == PHOTOMETRIC.YCBCR
        )

    @property
    def encoded_info(self) -> Optional[Union[JpegInfo, Jpeg2000Info]]:
        return self._encoded_info

    @cached_property
    def _encoded_info(self) -> Optional[Union[JpegInfo, Jpeg2000Info]]:
        compression = self.compression
        if compression == COMPRESSION.JPEG:
            header = self._page.jpegheader
            if header is not None:
                return Jpeg.info(bytes(header))
            return Jpeg.info(self.get_tile((0, 0)))
        if compression in (
            COMPRESSION.JPEG2000,
            COMPRESSION.JPEG_2000_LOSSY,
            COMPRESSION.APERIO_JP2000_YCBC,
            COMPRESSION.APERIO_JP2000_RGB,
        ):
            return Jpeg2000.parse(self.get_tile((0, 0)))
        return None

    @property
    def photometric_interpretation(self) -> PHOTOMETRIC:
        info = self.encoded_info
        if isinstance(info, JpegInfo):
            if info.rgb_signalled:
                return PHOTOMETRIC.RGB
            if info.subsampling not in (None, (1, 1)):
                return PHOTOMETRIC.YCBCR
        elif isinstance(info, Jpeg2000Info):
            if info.uses_mct or info.subsampling not in (None, (1, 1)):
                return PHOTOMETRIC.YCBCR
            if self.compression == COMPRESSION.APERIO_JP2000_YCBC:
                return PHOTOMETRIC.YCBCR
        if self._decodes_ycbcr_jpeg:
            return PHOTOMETRIC.RGB
        return PHOTOMETRIC(self._page.photometric)

    @property
    def subsampling(self) -> Optional[tuple[int, int]]:
        info = self.encoded_info
        if info is not None:
            return info.subsampling
        if self._decodes_ycbcr_jpeg:
            return None
        return self._page.subsampling

    @property
    def samples_per_pixel(self) -> int:
        return self._page.samplesperpixel

    @property
    def bit_depth(self) -> int:
        return self._page.bitspersample

    @property
    def focal_plane(self) -> float:
        return 0.0

    @property
    def optical_path(self) -> str:
        # Not sure if optical paths are defined in tiff files...
        return "1"

    @property
    def image_size(self) -> Size:
        return self._image_size

    @property
    def tile_size(self) -> Size:
        return self._tile_size

    @property
    def tiled_size(self) -> Size:
        return self._tiled_size

    @cached_property
    def _tiled_size(self) -> Size:
        """Computed once, because it is used on every tile read and the image and tile
        sizes do not change."""
        if self.tile_size == Size(0, 0):
            return Size(1, 1)
        return self.image_size.ceil_div(self.tile_size)

    @property
    def compressed_size(self) -> int:
        return self._compressed_size

    @cached_property
    def _compressed_size(self) -> int:
        frames = sum(self._page.databytecounts)
        if self._page.jpegheader is not None:
            jpeg_header_length = len(self._page.jpegheader)
        elif self._page.jpegtables is not None:
            jpeg_header_length = len(self._page.jpegtables)
        else:
            jpeg_header_length = 0
        return frames + len(self._page.dataoffsets) * jpeg_header_length

    def get_tiles(self, tile_positions: Sequence[tuple[int, int]]) -> Iterator[bytes]:
        return (self.get_tile(tile) for tile in tile_positions)

    def get_decoded_tiles(
        self, tile_positions: Sequence[tuple[int, int]]
    ) -> Iterator[np.ndarray]:
        return (self.get_decoded_tile(tile) for tile in tile_positions)

    def get_all_tiles(self, raw: bool = False) -> Iterator[bytes]:
        # Only natively tiled images have stored tiles to serve raw.
        return (
            self.get_tile(tile.to_tuple()) for tile in self._tiled_region.iterate_all()
        )

    def get_all_tiles_decoded(self) -> Iterator[np.ndarray]:
        return (
            self.get_decoded_tile(tile.to_tuple())
            for tile in self._tiled_region.iterate_all()
        )

    def close(self) -> None:
        self._file.close()

    @staticmethod
    def _is_planar_separate(page: TiffPage) -> bool:
        """True if each sample of the page is stored as a plane of its own."""
        return page.planarconfig == PLANARCONFIG.SEPARATE and page.samplesperpixel > 1

    def _decode_page(self) -> np.ndarray:
        """Decode the whole page, with the samples as the last axis."""
        image = self._page.asarray(squeeze=True)
        if self._is_planar_separate(self._page):
            return np.moveaxis(image, 0, -1)
        return image

    def _read_frame(self, index: int) -> bytes:
        """Read frame bytes at index from file.

        Parameters
        ----------
        index: int
            Index of frame to read.

        Returns
        ----------
        bytes
            Frame bytes.
        """
        return self._file.read(
            self._page.dataoffsets[index], self._page.databytecounts[index]
        )

    def _read_frames(self, indices: Sequence[int]) -> list[bytes]:
        return self._file.read_multiple(
            [
                (self._page.dataoffsets[index], self._page.databytecounts[index])
                for index in indices
            ]
        )

    def _check_if_tile_inside_image(self, tile_position: Point) -> bool:
        """Return true if tile position is inside tiled image."""
        return (
            0 <= tile_position.x < self.tiled_size.width
            and 0 <= tile_position.y < self.tiled_size.height
        )

    def _validated_tile_point(self, tile_position: tuple[int, int]) -> Point:
        """Return the tile position as a `Point`, raising if it is outside the tiled
        image.

        Unchecked, an out of range position silently serves another tile: a position
        one past the last column maps to the same frame index as the first column of
        the next row, and a negative position indexes backwards from the last frame.
        """
        tile_point = Point.from_tuple(tile_position)
        if not self._check_if_tile_inside_image(tile_point):
            raise ValueError(
                f"Tile {tile_point} is outside tiled size {self.tiled_size}"
            )
        return tile_point

    @staticmethod
    def _get_value_from_tiff_tags(
        tiff_tags: TiffTags, value_name: str
    ) -> Optional[str]:
        return next(
            (str(tag.value) for tag in tiff_tags if tag.name == value_name), None
        )

    def _calculate_scale(self, base_size: Size) -> float:
        """Calculate scale of image in relation to base size."""
        return base_size.width / self.image_size.width

    def _calculate_pyramidal_index(
        self,
        scale: float,
    ) -> int:
        float_index = math.log2(scale)
        index = int(round(float_index))
        TOLERANCE = 1e-2
        if not math.isclose(float_index, index, abs_tol=TOLERANCE):
            raise NonDyadicPyramidLevelError(
                f"Pyramid index needs to be integer. Got {float_index} that is more "
                f"than set tolerance {TOLERANCE} from the closest integer {index}. "
            )
        return index

    def _calculate_mpp(self, base_mpp: SizeMm, scale: float) -> SizeMm:
        return base_mpp * scale


class NativeTiledTiffImage(BaseTiffImage, metaclass=ABCMeta):
    """Meta class for images that are natively tiled (e.g. not ndpi)"""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        add_rgb_colorspace_fix: bool = False,
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        add_rgb_colorspace_fix: bool = False
            If to add color space fix for rgb image data.
        """
        super().__init__(page, file, add_rgb_colorspace_fix)
        self._jpeg_tables = page.jpegtables

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        """Read a tile with a single read at its byte range if it has one. Otherwise
        read it as the frame of the page it is stored in."""
        tile_point = self._validated_tile_point(tile_position)
        lookup = self._tile_lookup
        if lookup is not None:
            positions, lengths = lookup
            index = tile_point.y * self.tiled_size.width + tile_point.x
            length = lengths[index]
            if length >= 0:
                return self._tile_frame_reader.read(positions[index], length)
        return self._read_tile_frame(self._tile_point_to_frame_index(tile_point))

    def get_tiles(self, tile_positions: Sequence[tuple[int, int]]) -> Iterator[bytes]:
        """Read tiles as `get_tile()` does. Tiles that have a byte range are read in one
        batch, which joins the reads of tiles stored next to each other."""
        tile_points = [
            self._validated_tile_point(tile_position)
            for tile_position in tile_positions
        ]
        lookup = self._tile_lookup
        if lookup is None:
            frame_indices = [
                self._tile_point_to_frame_index(tile_point)
                for tile_point in tile_points
            ]
            frames = self._read_frames(frame_indices)
            return (
                self._prepare_tile_frame(frame_index, frame)
                for frame_index, frame in zip(frame_indices, frames)
            )
        positions, lengths = lookup
        width = self.tiled_size.width
        indices = [tile_point.y * width + tile_point.x for tile_point in tile_points]
        located = iter(
            self.frame_reader.read_multiple(
                [
                    (positions[index], lengths[index])
                    for index in indices
                    if lengths[index] >= 0
                ]
            )
        )
        return iter(
            [
                (
                    next(located)
                    if lengths[index] >= 0
                    else self._read_tile_frame(
                        self._tile_point_to_frame_index(tile_point)
                    )
                )
                for index, tile_point in zip(indices, tile_points)
            ]
        )

    @cached_property
    def _tile_lookup(
        self,
    ) -> Optional[tuple[memoryview, memoryview]]:
        """The positions and lengths of the tile byte ranges, for reading a tile. They
        are memoryviews of the arrays. An item of a memoryview is a plain int, and is
        got several times faster than an item of an array. Unlike a list, a memoryview
        shares the memory of the array."""
        byte_ranges = self.tile_byte_ranges
        if byte_ranges is None:
            return None
        return memoryview(byte_ranges.positions), memoryview(byte_ranges.lengths)

    @property
    def frame_reader(self) -> FrameReader:
        """The reader of the file. For a page with jpeg tables, it puts the tables in
        place of the abbreviated header of every frame read."""
        return self._tile_frame_reader

    @cached_property
    def _tile_frame_reader(self) -> FrameReader:
        """Made when first used, because it may read a tile to find the prefix."""
        reader = self._file.frame_reader
        prefix_and_scan_offset = self._jpeg_prefix_and_scan_offset
        if prefix_and_scan_offset is None:
            return reader
        prefix, scan_offset = prefix_and_scan_offset
        return reader.with_prefix(prefix, scan_offset)

    @cached_property
    def _jpeg_prefix_and_scan_offset(self) -> Optional[tuple[bytes, int]]:
        """The header that goes before the scan of every tile, and where the scan of a
        stored tile starts. The header holds the jpeg tables of the page (and, for svs,
        the rgb color space fix). Both are the same for every tile of the page.

        They are found from the first stored tile when first used. This is the only
        place they are found for the page. None if the page has no jpeg tables or no
        stored tile."""
        if not self._jpeg_tables:
            return None
        first_stored = next(
            (
                index
                for index, bytecount in enumerate(self._page.databytecounts)
                if bytecount > 0
            ),
            None,
        )
        if first_stored is None:
            return None
        return Jpeg.calculate_prefix_and_scan_offset(
            self._read_frame(first_stored),
            self._jpeg_tables,
            self._add_rgb_colorspace_fix,
        )

    def _read_tile_frame(self, frame_index: int) -> bytes:
        """Read the tile frame at frame index, ready to serve."""
        return self._prepare_tile_frame(frame_index, self._read_frame(frame_index))

    def _prepare_tile_frame(self, frame_index: int, frame: bytes) -> bytes:
        """Make a frame just read from the page ready to serve, by prepending the
        page's jpeg tables to the abbreviated frame when the page uses them, or by
        swapping the bytes of pixels stored in the other byte order (otherwise the
        frame is served as read).

        The single seam shared by `get_tile` and `get_tiles`, so that a subclass
        serving a frame the page does not store (see `SparseTiledLevelImage`) only has
        to override this to reach both.
        """
        if self._must_swap_bytes:
            assert self._page.dtype is not None
            return np.frombuffer(frame, self._page.dtype).byteswap().tobytes()
        if not self._jpeg_tables:
            return frame
        return self._add_jpeg_tables(frame, self._jpeg_tables)

    @cached_property
    def _must_swap_bytes(self) -> bool:
        """True if the tiles are stored uncompressed in the other byte order than that
        of the machine, so their bytes are swapped to be the pixels."""
        return (
            self._page.compression == COMPRESSION.NONE
            and self._page.bitspersample in (16, 32, 64)
            and self._page.parent.byteorder != _NATIVE_BYTE_ORDER
        )

    @property
    def tile_byte_ranges(self) -> Optional[TileByteRanges]:
        return self._tile_byte_ranges

    @cached_property
    def _tile_byte_ranges(self) -> Optional[TileByteRanges]:
        """Built when first asked for."""
        if self._must_swap_bytes:
            return None
        minimum_length = 1
        if self._jpeg_tables:
            prefix_and_scan_offset = self._jpeg_prefix_and_scan_offset
            if prefix_and_scan_offset is None:
                return None
            # A frame shorter than the header that the frame reader skips is not an
            # abbreviated jpeg, and is not read that way.
            _, scan_offset = prefix_and_scan_offset
            minimum_length = scan_offset + 1
        width = self.tiled_size.width
        return TileByteRanges.from_frames(
            self._tile_frame_indices(),
            self._page.dataoffsets,
            self._page.databytecounts,
            minimum_length,
            (
                tile_point.y * width + tile_point.x
                for tile_point in self._tiles_read_through_image()
            ),
        )

    def _tile_frame_indices(self) -> NDArray[np.int64]:
        """Index of the frame of each tile, in row-major order. This is the array form
        of `_tile_point_to_frame_index()`."""
        return np.arange(self.tiled_size.area, dtype=np.int64)

    def _tiles_read_through_image(self) -> Iterator[Point]:
        """Tiles that `get_tile()` serves as something other than their stored bytes.
        Tiles that are not stored are left out."""
        return iter(())

    def _add_jpeg_tables(self, tile: bytes, tables: bytes) -> bytes:
        """Put the prefix of the page (see `_jpeg_prefix_and_scan_offset`) before an
        abbreviated jpeg tile. The prefix holds the jpeg tables of the page (and, for
        svs, the rgb color space fix). Only called when the page has jpeg tables."""
        prefix_and_scan_offset = self._jpeg_prefix_and_scan_offset
        if prefix_and_scan_offset is None:
            # The page has no stored tile to find it from, so find it from this one.
            prefix_and_scan_offset = Jpeg.calculate_prefix_and_scan_offset(
                tile, tables, self._add_rgb_colorspace_fix
            )
        prefix, scan_offset = prefix_and_scan_offset
        return Jpeg.add_jpeg_prefix(prefix, scan_offset, tile)

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        tile_point = Point.from_tuple(tile_position)
        if not self._check_if_tile_inside_image(tile_point):
            shape = self.tile_size.to_tuple()
            if self.samples_per_pixel > 1:
                shape = self.tile_size.to_tuple() + (self.samples_per_pixel,)

            return np.full(
                shape,
                fill_value=self.fill_value,
                dtype=self.np_dtype,
            )

        frame_index = self._tile_point_to_frame_index(tile_point)
        # The page decodes data in the byte order of the file.
        if self._must_swap_bytes:
            frame = self._read_frame(frame_index)
        else:
            frame = self.get_tile(tile_position)
        data, _, _ = self._page.decode(frame, frame_index)
        assert isinstance(data, np.ndarray)
        return data.squeeze((0, 3) if self.samples_per_pixel == 1 else 0)

    def _tile_point_to_frame_index(self, tile_point: Point) -> int:
        """Return linear frame index for tile position."""
        frame_index = tile_point.y * self.tiled_size.width + tile_point.x
        return frame_index

    def get_all_tiles(self, raw: bool = False) -> Iterator[bytes]:
        if not raw:
            return super().get_all_tiles()
        return (
            self._read_frame(self._tile_point_to_frame_index(tile))
            for tile in self._tiled_region.iterate_all()
        )


class NativeTiledLevelImage(NativeTiledTiffImage, LevelTiffImage):
    """A pyramid level whose tiles are natively tiled and served as-is, with scale,
    pyramid index, and pixel spacing derived from the base level, for formats that need
    only this plain passthrough level."""

    def __init__(
        self, page: TiffPage, file: OpenTileFile, base_size: Size, base_mpp: SizeMm
    ):
        """Parameters
        ----------
        page: TiffPage
            TiffPage defining the level.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of the base level in the pyramid.
        base_mpp: SizeMm
            Pixel spacing (um/pixel) of the base level in the pyramid.
        """
        super().__init__(page, file)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self._scale)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, "
            f"{self._base_size}, {self._base_mpp})"
        )

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return None

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pyramid_index(self) -> int:
        return self._pyramid_index


class ExplicitScaleLevelTiffImage(BaseTiffImage, LevelTiffImage, metaclass=ABCMeta):
    """Base class for a pyramid level given its scale and origin offset by the tiler,
    instead of deriving them from the level and base sizes. A level cropped from the
    base level has a size ratio that is not its downsample, and a non-zero origin
    offset.

    A subclass combining this with another `BaseTiffImage` subclass lists this class
    first, so that its `__init__` runs first and passes the remaining arguments on."""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_mpp: SizeMm,
        scale: float,
        origin_offset: Optional[PointF] = None,
        **kwargs: Any,
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the level.
        file: OpenTileFile
            File to read data from.
        base_mpp: SizeMm
            Mpp (um/pixel) for the base level in the pyramid.
        scale: float
            Downsample of this level relative to the base level.
        origin_offset: Optional[PointF] = None
            Position of the level's first pixel on the base level, in base-level
            pixels (see `LevelTiffImage.origin_offset`). Defaults to zero.
        **kwargs: Any
            Passed on to the next class's `__init__` (e.g. `tile_size` of
            `BaseTiffImage`).
        """
        super().__init__(page, file, **kwargs)
        self._base_mpp = base_mpp
        self._scale = scale
        self._pyramid_index = self._calculate_pyramidal_index(scale)
        self._mpp = self._calculate_mpp(base_mpp, scale)
        self._origin_offset = origin_offset or PointF(0, 0)

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def pixel_spacing(self) -> SizeMm:
        return self._mpp / 1000

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pyramid_index(self) -> int:
        return self._pyramid_index

    @property
    def origin_offset(self) -> PointF:
        return self._origin_offset


class NativeTiledThumbnailImage(NativeTiledTiffImage, ThumbnailTiffImage):
    """Natively tiled thumbnail served as-is, scaled from the pyramid base level."""

    def __init__(
        self, page: TiffPage, file: OpenTileFile, base_size: Size, base_mpp: SizeMm
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the thumbnail.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of the base level in the pyramid.
        base_mpp: SizeMm
            Pixel spacing (um/pixel) of the base level in the pyramid.
        """
        super().__init__(page, file)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, "
            f"{self._base_size}, {self._base_mpp})"
        )

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pixel_spacing(self) -> SizeMm:
        return self._mpp / 1000

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return None


class DecodedTiledTiffImage(BaseTiffImage, metaclass=ABCMeta):
    """Meta class for images that are not natively tiled and have no per-tile encoded
    representation (e.g. strip-stored or uncompressed pages). The whole page is decoded
    once and served as a tile grid; `get_tile` returns the raw pixel bytes of the
    cropped region since there is nothing to pass through.

    Subclasses must set `self._tile_size` (the requested grid tile size) and recompute
    `self._tiled_region` after calling `super().__init__`."""

    @property
    def compression(self) -> COMPRESSION:
        """Tiles are decoded and served as raw pixels, so compression is NONE."""
        return COMPRESSION.NONE

    @cached_property
    def _decoded_image(self) -> np.ndarray:
        """The whole page decoded once (tifffile reassembles the strips/tiles)."""
        return self._decode_page()

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        """Return the decoded tile at tile position, cropped from the decoded page and
        padded with the fill value where the tile extends past the image edge.

        Parameters
        ----------
        tile_position: Tuple[int, int]
            Tile position to get.

        Returns
        ----------
        np.ndarray
            Decoded tile at position.
        """
        point = Point.from_tuple(tile_position)
        if not self._check_if_tile_inside_image(point):
            raise ValueError(f"Tile {tile_position} is outside {self.tiled_size}.")
        left = point.x * self.tile_size.width
        top = point.y * self.tile_size.height
        region = self._decoded_image[
            top : top + self.tile_size.height, left : left + self.tile_size.width
        ]
        pad_height = self.tile_size.height - region.shape[0]
        pad_width = self.tile_size.width - region.shape[1]
        if pad_height or pad_width:
            padding = [(0, pad_height), (0, pad_width)] + [(0, 0)] * (region.ndim - 2)
            region = np.pad(region, padding, constant_values=self.fill_value)
        return region

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        """Return the tile at tile position as raw pixel bytes. There is no per-tile
        encoded data, so the "encoded" tile is the raw bytes of the decoded tile.

        Parameters
        ----------
        tile_position: Tuple[int, int]
            Tile position to get.

        Returns
        ----------
        bytes
            Raw pixel bytes of the tile at position.
        """
        return self.get_decoded_tile(tile_position).tobytes()


class OverlappingLevelTiffImage(ExplicitScaleLevelTiffImage, NativeTiledTiffImage):
    """Level image whose stored tiles do not form opentile's regular tile grid and so
    must be composed by the consumer (see `TiffImage.overlap`).

    Despite the name, this covers two cases: formats whose source tiles overlap their
    neighbours (Trestle, Ventana), and levels with a non-overlapping but irregular
    native tiling (JPEG XR ndpi). The raw stored tiles are read by native grid position
    exactly like any NativeTiledTiffImage; `overlap` additionally describes how to
    compose them into the regular grid - de-overlapping when the tiles overlap, or a
    plain stitch when the overlap is zero.
    """

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_mpp: SizeMm,
        scale: float,
        overlap: TileOverlap,
        origin_offset: Optional[PointF] = None,
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        base_mpp: SizeMm
            Mpp (um/pixel) for the base level in the pyramid.
        scale: float
            Downsample of this level relative to the base level. Computed by the
            tiler from whichever dimension forms a clean pyramid (the de-overlapped
            size for Trestle, the raw mosaic for Ventana).
        overlap: TileOverlap
            Placement of this level's overlapping source tiles.
        origin_offset: Optional[PointF] = None
            Position of the level's first pixel on the base level, in base-level
            pixels (see `LevelTiffImage.origin_offset`). Defaults to zero.
        """
        super().__init__(page, file, base_mpp, scale, origin_offset)
        self._overlap = overlap

    @property
    def overlap(self) -> TileOverlap:
        return self._overlap

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return None


class SparseTiledLevelImage(NativeTiledTiffImage, LevelTiffImage):
    """Level image for a natively tiled JPEG pyramid whose tiles may be sparse.

    Missing tiles (zero-length frame, or a frame index past the stored frames) are
    served as a blank (white) tile built from the first valid frame. Used by formats
    that leave un-scanned tiles out of the pyramid (Philips, Argos).
    """

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        base_mpp: SizeMm,
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of base level in pyramid.
        base_mpp: SizeMm
            Mpp (um/pixel) for base level in pyramid.
        """
        super().__init__(page, file)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self._scale)
        self._mpp = self._calculate_mpp(self._base_mpp, self._scale)
        self._blank_tile = self._create_blank_tile()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, "
            f"{self._base_size}, {self._base_mpp})"
        )

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        """Handling of sparse tiles assumes JPEG compression."""
        return [COMPRESSION.JPEG]

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pyramid_index(self) -> int:
        return self._pyramid_index

    @property
    def blank_tile(self) -> bytes:
        """Return blank tile."""
        return self._blank_tile

    def _create_blank_tile(self, luminance: float = 1.0) -> bytes:
        """Create a blank tile from a valid tile. Uses the first found
        valid frame (first frame with non-zero value in databytescounts) and
        fills that image with white.

        Parameters
        ----------
        luminance: float = 1.0
            Luminance for tile, 0 = black, 1 = white.

        Returns
        ----------
        bytes:
            Frame bytes from blank tile.

        """
        try:
            # Get first frame in page that is not 0 bytes
            valid_frame_index = next(
                index
                for index, datalength in enumerate(self._page.databytecounts)
                if datalength != 0
            )
        except StopIteration as exception:
            raise ValueError("Could not find valid frame in image.") from exception
        tile = self._read_frame(valid_frame_index)
        prefix_and_scan_offset = self._jpeg_prefix_and_scan_offset
        if prefix_and_scan_offset is not None:
            prefix, scan_offset = prefix_and_scan_offset
            tile = Jpeg.add_jpeg_prefix(prefix, scan_offset, tile)
        tile = Jpeg.fill_frame(tile, luminance)
        return tile

    def _is_sparse(self, index: int) -> bool:
        """Return True if the frame at index is sparse, i.e. not stored in the page:
        either its byte count is zero or the index is past the stored frames."""
        return (
            index >= len(self._page.databytecounts)
            or self._page.databytecounts[index] == 0
        )

    def _prepare_tile_frame(self, frame_index: int, frame: bytes) -> bytes:
        """Serve the blank tile of a sparse frame as read.

        The blank tile bypasses `_add_jpeg_tables`: it is already a complete jpeg (
        `_create_blank_tile` splices the page's tables in before filling it, and the
        fill re-encodes the frame with its own header layout), so its scan data starts
        at a different offset than a stored abbreviated tile's. Passing it through
        would both insert the tables a second time and cut it at an offset cached from
        whichever tile kind happened to be read first, corrupting the other kind.
        """
        if self._is_sparse(frame_index):
            return frame
        return super()._prepare_tile_frame(frame_index, frame)

    def _read_frames(self, indices: Sequence[int]) -> list[bytes]:
        """Read frames at frame indices from image, reading only those the page
        actually stores and serving the blank tile for the sparse ones."""
        stored_frames = iter(
            super()._read_frames(
                [index for index in indices if not self._is_sparse(index)]
            )
        )
        return [
            self.blank_tile if self._is_sparse(index) else next(stored_frames)
            for index in indices
        ]

    def _read_frame(self, index: int) -> bytes:
        """Read frame at frame index from image. Return blank tile if tile is
        sparse (length of frame is zero or frame index is outside length of
        frames).

        Parameters
        ----------
        index: int
            Frame index to read from image.

        Returns
        ----------
        bytes:
            Frame bytes from frame index or blank tile.

        """
        if self._is_sparse(index):
            return self.blank_tile
        return super()._read_frame(index)


class StripedTiffImage(BaseTiffImage):
    """Image served as one tile, stored as horizontal strips or as tiles (e.g. label,
    overview and thumbnail images).

    `get_tile((0, 0))` returns the whole image. A single strip or tile is served as
    stored, with the jpeg tables of the page added to a jpeg that uses them. JPEG strips
    and JPEG tiles are joined into a single JPEG, without loss. Other pages of several
    strips or tiles, and tiles that differ in sampling or quantization tables, are
    decoded and served as raw pixels: LZW strips, for example, can not be joined, as
    each is an independently terminated stream, and neither can strips holding one
    sample each. An uncompressed page is also decoded if its bytes are not the pixels,
    being bit-packed or in the other byte order.
    """

    # Number of rows of stored tiles above the image, for an image that is a crop of
    # the page.
    _tile_row_offset = 0

    def __init__(self, page: TiffPage, file: OpenTileFile):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the page.
        file: OpenTileFile
            File to read data from.

        Raises
        ----------
        UnsupportedFileError
            If the samples of the page differ in bit depth.
        """
        # tifffile gives one bit depth per sample only if they differ, e.g. RGB565.
        if isinstance(page.bitspersample, tuple):
            raise UnsupportedFileError(
                f"Samples of differing bit depths {page.bitspersample} are not "
                "supported."
            )
        has_several_chunks = len(page.dataoffsets) > 1
        self._is_tile_grid = page.is_tiled and has_several_chunks
        # True if the stored data can not be served as the tile, so is decoded.
        # Set before the base class init, where ArgosLabelImage reads a tile.
        self._must_decode_page = (
            has_several_chunks
            and (page.compression != COMPRESSION.JPEG or self._is_planar_separate(page))
        ) or (
            page.compression == COMPRESSION.NONE and not self._holds_native_pixels(page)
        )
        add_rgb_colorspace_fix = (
            page.compression == COMPRESSION.JPEG and page.photometric == PHOTOMETRIC.RGB
        )
        super().__init__(page, file, add_rgb_colorspace_fix)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._page}, {self._file})"

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return None

    @property
    def tile_size(self) -> Size:
        if self._is_tile_grid or (self._page.is_tiled and self._must_decode_page):
            # A grid of tiles is served as one tile the size of the image, and so is
            # a stored tile that is decoded.
            return self.image_size
        # A single stored tile may be larger than the image, and is served as stored.
        return super().tile_size

    @property
    def compression(self) -> COMPRESSION:
        if self._must_decode:
            return COMPRESSION.NONE
        return super().compression

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        if tile_position != (0, 0):
            raise ValueError("Non-tiled image, expected tile_position (0, 0)")
        if self._is_tile_grid and not self._must_decode_page:
            concatenated = self._concatenated_tiles
            if concatenated is not None:
                return concatenated
        if self._must_decode:
            return self.get_decoded_tile(tile_position).tobytes()
        if self.compression != COMPRESSION.JPEG:
            return self._read_frame(0)
        frames = self._read_frames(range(len(self._page.dataoffsets)))
        return Jpeg.concatenate_scans(
            iter(frames), self._page.jpegtables, self._add_rgb_colorspace_fix
        )

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        if tile_position != (0, 0):
            raise ValueError("Non-tiled image, expected tile_position (0, 0)")
        return self._decode_page()

    @property
    def _must_decode(self) -> bool:
        return self._must_decode_page or (
            self._is_tile_grid and self._concatenated_tiles is None
        )

    @cached_property
    def _concatenated_tiles(self) -> Optional[bytes]:
        """The jpeg tiles of the image joined to one jpeg, or None if they can not be.
        Kept, as these images are small."""
        columns = math.ceil(self._page.imagewidth / self._page.tilewidth)
        indices = range(self._tile_row_offset * columns, len(self._page.dataoffsets))
        try:
            return Jpeg.concatenate_tiles(
                self._read_frames(indices),
                self._page.jpegtables,
                columns,
                self.image_size,
                self._add_rgb_colorspace_fix,
            )
        except JpegConcatenateError:
            return None

    @staticmethod
    def _holds_native_pixels(page: TiffPage) -> bool:
        """True if the data of an uncompressed page is its pixels as held in memory:
        whole bytes per sample, in the byte order of the machine."""
        if page.bitspersample == 8:
            return True
        return (
            page.bitspersample % 8 == 0 and page.parent.byteorder == _NATIVE_BYTE_ORDER
        )


class StripedThumbnailImage(StripedTiffImage, ThumbnailTiffImage):
    """Striped thumbnail image, scaled relative to the pyramid base level."""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        base_mpp: SizeMm,
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the thumbnail.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of the base level in the pyramid.
        base_mpp: SizeMm
            Pixel spacing (um/pixel) of the base level in the pyramid.
        """
        super().__init__(page, file)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def scale(self) -> float:
        return self._scale


class StripedAssociatedImage(StripedTiffImage, AssociatedTiffImage):
    """Striped associated image (e.g. overview/macro) with no defined pixel spacing."""

    @property
    def pixel_spacing(self) -> Optional[SizeMm]:
        return None


class DecodedSingleFrameImage(BaseTiffImage, metaclass=ABCMeta):
    """Meta class for an uncompressed, multi-strip page served as one tile.

    The strips are read and assembled into one raw-pixel tile; there is no per-tile
    encoded representation to pass through, so the image is served uncompressed. Unlike
    `DecodedTiledTiffImage` the whole page is one tile, not a grid.
    """

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        # Only uncompressed pages: the tile is served as raw pixels, so the reported
        # (inherited) compression of NONE must match the served bytes.
        return [COMPRESSION.NONE]

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        if tile_position != (0, 0):
            raise ValueError("Non-tiled image, expected tile_position (0, 0)")
        return self._decode_page()

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        return self.get_decoded_tile(tile_position).tobytes()


class DecodedAssociatedImage(DecodedSingleFrameImage, AssociatedTiffImage):
    """Uncompressed associated image (label or macro) served as raw pixels."""

    @property
    def pixel_spacing(self) -> Optional[SizeMm]:
        return None


class DecodedThumbnailImage(DecodedSingleFrameImage, ThumbnailTiffImage):
    """Uncompressed thumbnail served as raw pixels, scaled from the base level."""

    def __init__(
        self, page: TiffPage, file: OpenTileFile, base_size: Size, base_mpp: SizeMm
    ):
        """
        Parameters
        ----------
        page: TiffPage
            TiffPage defining the thumbnail.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of the base level in the pyramid.
        base_mpp: SizeMm
            Pixel spacing (um/pixel) of the base level in the pyramid.
        """
        super().__init__(page, file)
        self._base_size = base_size
        self._scale = self._calculate_scale(base_size)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pixel_spacing(self) -> SizeMm:
        return self._mpp / 1000
