#    Copyright 2021-2026 SECTRA AB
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

"""Levels that are not tiled as served, but re-tiled by lossless jpeg cropping."""

from abc import ABCMeta, abstractmethod
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Optional

import numpy as np
from imagecodecs import jpeg_decode
from tifffile import COMPRESSION, PHOTOMETRIC, TiffPage

from opentile.cache import lru_cached_method
from opentile.config import get_settings
from opentile.file import OpenTileFile
from opentile.geometry import Point, Size, SizeMm
from opentile.jpeg import Jpeg
from opentile.tiff_image import LevelTiffImage
from opentile.tiff_image_bases import BaseTiffImage
from opentile.tile_crop import FrameCrops, TileCrop


class CroppedTiledImage(BaseTiffImage, LevelTiffImage, metaclass=ABCMeta):
    """Level re-tiled by lossless cropping of tiles from larger jpeg frames.

    Subclasses set `_focal_plane` and `_mpp`, from the metadata of their format."""

    _focal_plane: float
    _mpp: SizeMm

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        tile_size: Size,
    ):
        """Level re-tiled from jpeg frames.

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
        super().__init__(page, file, tile_size=tile_size)
        self._base_size = base_size
        self._file_frame_size = self._get_file_frame_size()
        self._frame_size = Size.max(self.tile_size, self._file_frame_size)
        self._scale = self._calculate_scale(self._base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self._scale)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, "
            f"{self._base_size}, {self.tile_size}"
        )

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return [COMPRESSION.JPEG]

    @property
    def suggested_minimum_chunk_size(self) -> int:
        return max(self._frame_size.width // self._tile_size.width, 1)

    @property
    def tile_size(self) -> Size:
        """The size of the tiles to generate."""
        return self._tile_size

    @property
    def frame_size(self) -> Size:
        """The default read size used for reading frames."""
        return self._frame_size

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pyramid_index(self) -> int:
        return self._pyramid_index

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

    @abstractmethod
    def _read_crop_frames(
        self, all_frame_crops: Sequence[FrameCrops]
    ) -> Iterator[tuple[FrameCrops, bytes]]:
        """Yield the jpeg frame to take each of the frame crops from."""
        raise NotImplementedError()

    @abstractmethod
    def _get_file_frame_size(self) -> Size:
        """Return size of single frame/stripe in file."""
        raise NotImplementedError()

    @abstractmethod
    def _get_frame_size_for_tile(self, tile_position: Point) -> Size:
        """Return frame size used for creating tile at tile position."""
        raise NotImplementedError()

    def get_tile(self, tile_position: tuple[int, int]) -> bytes:
        return next(self.get_tiles([tile_position]))

    def get_decoded_tile(self, tile_position: tuple[int, int]) -> np.ndarray:
        return next(self.get_decoded_tiles([tile_position]))

    def get_tiles(self, tile_positions: Sequence[tuple[int, int]]) -> Iterator[bytes]:
        all_frame_crops = self._group_by_frame(tile_positions)
        return self._iterate_tiles(tile_positions, all_frame_crops)

    def get_decoded_tiles(
        self, tile_positions: Sequence[tuple[int, int]]
    ) -> Iterator[np.ndarray]:
        return (jpeg_decode(tile) for tile in self.get_tiles(tile_positions))

    def _iterate_tiles(
        self,
        tile_positions: Sequence[tuple[int, int]],
        all_frame_crops: Sequence[FrameCrops],
    ) -> Iterator[bytes]:
        """Yield a tile for each position, in the order of the positions.

        Parameters
        ----------
        tile_positions: Sequence[Tuple[int, int]]
            Tile positions to yield tiles for.
        all_frame_crops: Sequence[FrameCrops]
            The tile positions grouped by frame, in the order the frames are first
            needed.

        Returns
        ----------
        Iterator[bytes]
            Iterator of tile bytes.
        """
        frames = self._read_crop_frames(all_frame_crops)
        tile_points = [Point.from_tuple(position) for position in tile_positions]
        # A tile is only kept until it has been yielded for its last position.
        remaining = Counter(tile_points)
        tiles: dict[Point, bytes] = {}
        for tile_point in tile_points:
            if tile_point not in tiles:
                frame_crops, frame = next(frames)
                tiles.update(self._crop_to_tiles(frame_crops, frame))
            remaining[tile_point] -= 1
            if remaining[tile_point] == 0:
                yield tiles.pop(tile_point)
            else:
                yield tiles[tile_point]

    def _crop_to_tiles(
        self, frame_crops: FrameCrops, frame: bytes
    ) -> dict[Point, bytes]:
        """Crop jpeg data to tiles.

        Parameters
        ----------
        frame_crops: FrameCrops
            The tiles to produce by cropping jpeg data.
        frame: bytes
            Data to crop from.

        Returns
        ----------
        Dict[Point, bytes]:
            Created tiles ordered by tile coordinate.
        """
        tiles = Jpeg.crop_multiple(frame, frame_crops.crop_parameters)
        return {tile.position: tiles[i] for i, tile in enumerate(frame_crops.tiles)}

    def _group_by_frame(
        self, tile_positions: Sequence[tuple[int, int]]
    ) -> list[FrameCrops]:
        """Group the crops of the tiles at the positions by the frame they are
        taken from.

        Parameters
        ----------
        tile_positions: Sequence[Point]
            List of position to sort.

        Returns
        ----------
        List[FrameCrops]
            The crops to take from each frame.

        """
        crops_by_frame: dict[Point, FrameCrops] = {}
        for tile_position in tile_positions:
            tile_point = Point.from_tuple(tile_position)
            if not self._check_if_tile_inside_image(tile_point):
                raise ValueError(
                    f"Tile {tile_point} is outside tiled size {self.tiled_size}"
                )
            frame_size = self._get_frame_size_for_tile(tile_point)
            tile = TileCrop(tile_point, self.tile_size, frame_size)
            if tile.frame_position in crops_by_frame:
                crops_by_frame[tile.frame_position].append(tile)
            else:
                crops_by_frame[tile.frame_position] = FrameCrops(tile)
        return list(crops_by_frame.values())


class OneFrameImage(CroppedTiledImage):
    """Level stored as one jpeg frame, or as jpeg strips that are joined into one,
    that should be tiled. The frame can be of any size (smaller or larger than the
    wanted tile size). The frame is padded to an even multiple of tile size.
    """

    def _read_image_size(self) -> Size:
        """Return the pixel size of the level, taken from the single frame's jpeg
        header rather than the tiff tags. The header of a strip only holds the size
        of that strip, so for several strips the tags are used.

        On heavily downsampled levels the two disagree: the tags round only the
        dimension that is fractional, while the jpeg adjusts both to preserve the
        aspect ratio (e.g. tags 322x167 for a jpeg of 322x166). The jpeg defines the
        coded mcu count and is authoritative. The rows the tags claim beyond it are
        mcu padding rather than scanned image, and are served as image data if they
        fall within the padding, or fail to decode if they do not.

        Falls back to the tiff tags if the frame holds no readable start of frame tag.
        """
        if len(self._page.dataoffsets) == 1 and self._page.databytecounts:
            header = self._file.read(
                self._page.dataoffsets[0],
                min(self._page.databytecounts[0], Jpeg.MAX_HEADER_BYTES),
            )
            jpeg_image_size = Jpeg.image_size(header)
            if jpeg_image_size is not None:
                return jpeg_image_size
        return super()._read_image_size()

    def _get_file_frame_size(self) -> Size:
        """Return size of the single frame in file. For single framed image
        this is equal to the level size.

        Returns
        ----------
        Size
            The size of frame in the file.
        """
        return self.image_size

    def _get_frame_size_for_tile(self, tile_position: Point) -> Size:
        """Return read frame size for tile position. For single frame image
        the read frame size is the image size rounded up to the closest tile
        size.

        Returns
        ----------
        Size
            The read frame size.
        """
        return ((self.frame_size) // self.tile_size + 1) * self.tile_size

    def _read_whole_frame(self) -> bytes:
        """Return the jpeg frame holding the whole image."""
        return Jpeg.concatenate_scans(
            iter(self._read_frames(range(len(self._page.dataoffsets)))),
            self._page.jpegtables,
            self._page.photometric == PHOTOMETRIC.RGB,
        )

    def _read_crop_frames(
        self, all_frame_crops: Sequence[FrameCrops]
    ) -> Iterator[tuple[FrameCrops, bytes]]:
        for frame_crops in all_frame_crops:
            yield (
                frame_crops,
                self._read_extended_frame(frame_crops.position, frame_crops.frame_size),
            )

    @lru_cached_method(maxsize=lambda: get_settings().ndpi_frame_cache)
    def _read_extended_frame(self, position: Point, frame_size: Size) -> bytes:
        """Return padded image covering tile coordinate as valid jpeg bytes.

        Parameters
        ----------
        frame_position: Point
            Upper left tile position that should be covered by the frame.
        frame_size: Size
            Size of the frame to read.

        Returns
        ----------
        bytes
            Frame
        """
        if position != Point(0, 0):
            raise ValueError("Frame position not (0, 0) for one frame level.")
        frame = self._read_whole_frame()
        if (
            self.image_size.width % self.mcu.width != 0
            or self.image_size.height % self.mcu.height != 0
        ):
            # Extend to whole MCUs
            even_size = Size.ceil_div(self.image_size, self.mcu) * self.mcu
            frame = Jpeg.manipulate_header(frame, even_size)
        # Use crop_multiple as it allows extending frame
        tile = Jpeg.crop_multiple(frame, [(0, 0, frame_size.width, frame_size.height)])[
            0
        ]
        return tile
