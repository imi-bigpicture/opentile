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

from collections.abc import Sequence
from datetime import datetime
from hashlib import md5
from typing import cast

import pytest
from decoy import Decoy
from tifffile import COMPRESSION, PHOTOMETRIC, TiffPage

from opentile.file import OpenTileFile
from opentile.formats import SvsTiler
from opentile.formats.svs.svs_image import SvsTiledImage
from opentile.geometry import Point, PointF, Size, SizeMm
from opentile.jpeg import Jpeg
from opentile.tiff_image import LevelTiffImage
from tests.filepaths import svs_file_path, svs_z_file_path


@pytest.fixture()
def tiler():
    try:
        with SvsTiler(svs_file_path) as tiler:
            yield tiler
    except FileNotFoundError:
        pytest.skip("Svs test file not found, skipping")


@pytest.fixture()
def z_tiler():
    try:
        with SvsTiler(svs_z_file_path) as tiler:
            yield tiler
    except FileNotFoundError:
        pytest.skip("Svs test file not found, skipping")


@pytest.fixture()
def level(tiler: SvsTiler):
    yield cast(SvsTiledImage, tiler.get_level(0))


@pytest.mark.unittest
class TestSvsTiler:
    @pytest.mark.parametrize(
        ["tile_point", "hash"],
        [
            ((15, 25), "77dd0a1320180cdeaf65b108cfbe9210"),
            ((35, 30), "3f0ecfc6d65d2c180bfdef04ae3dea07"),
        ],
    )
    def test_get_tile(
        self, level: SvsTiledImage, tile_point: tuple[int, int], hash: str
    ):
        # Arrange

        # Act
        tile = level.get_tile(tile_point)

        # Assert
        assert md5(tile).hexdigest() == hash

    @pytest.mark.parametrize(
        ["tile_point", "hash"],
        [
            ((15, 25), "9270f20e5f71f16280a2161e3afcd78f"),
            ((35, 30), "6a6af2f9aeabae92580e41515b596a25"),
        ],
    )
    def test_decoded_get_tile(
        self, level: SvsTiledImage, tile_point: tuple[int, int], hash: str
    ):
        # Arrange

        # Act
        tile = level.get_decoded_tile(tile_point)

        # Assert
        assert md5(tile.tobytes()).hexdigest() == hash

    def test_origin_offset_is_zero(self, tiler: SvsTiler):
        # Arrange

        # Act
        offsets = [level.origin_offset for level in tiler.levels]

        # Assert - every level covers the base level from its origin
        assert offsets == [PointF(0, 0)] * len(offsets)

    @pytest.mark.parametrize(
        ["tile_points", "hashes"],
        [
            (
                [(15, 25), (35, 30)],
                [
                    "77dd0a1320180cdeaf65b108cfbe9210",
                    "3f0ecfc6d65d2c180bfdef04ae3dea07",
                ],
            ),
        ],
    )
    def test_get_tiles(
        self,
        level: SvsTiledImage,
        tile_points: Sequence[tuple[int, int]],
        hashes: Sequence[str],
    ):
        # Arrange

        # Act
        tiles = level.get_tiles(tile_points)

        # Assert
        for tile, hash in zip(tiles, hashes):
            assert md5(tile).hexdigest() == hash

    @pytest.mark.parametrize(
        ["tile_point", "hash"],
        [
            ((0, 0), "39cd03448940f38007e0e35bb4879542"),
            ((50, 50), "5a292f7e56e73e805eb1f2473182d6bf"),
        ],
    )
    def test_get_scaled_tile(
        self, tiler: SvsTiler, tile_point: tuple[int, int], hash: str
    ):
        # Arrange
        level = cast(SvsTiledImage, tiler.get_level(1))

        # Act
        tile = level._get_scaled_tile(Point.from_tuple(tile_point))

        # Assert
        assert md5(tile).hexdigest() == hash

    def test_get_scaled_tile_rgb_is_not_chroma_subsampled(self, tiler: SvsTiler):
        """A re-encoded scaled tile from an RGB level must keep full-resolution
        components. Aperio's RGB JPEG carries a bogus YCbCrSubSampling=(2,2)
        tag; applying it here would subsample the RGB channels and corrupt the
        tile, so the JPEG must be 4:4:4 -- an 8x8 MCU."""
        # Arrange
        level = cast(SvsTiledImage, tiler.get_level(1))
        assert level.photometric_interpretation == PHOTOMETRIC.RGB

        # Act
        tile = level._get_scaled_tile(Point.from_tuple((0, 0)))

        # Assert -- an 8x8 MCU means no chroma subsampling (4:4:4).
        assert Jpeg.get_mcu(tile) == Size(8, 8)

    @pytest.mark.parametrize(
        ["tile", "right", "bottom"],
        [
            (Point(178, 127), False, False),
            (Point(178, 128), False, True),
            (Point(179, 127), True, False),
            (Point(179, 128), True, True),
        ],
    )
    def test_tile_is_at_edge(
        self, level: SvsTiledImage, tile: Point, right: bool, bottom: bool
    ):
        # Arrange

        # Act
        tile_is_at_right_edge = level._tile_is_at_right_edge(tile)
        tile_is_at_bottom_edge = level._tile_is_at_bottom_edge(tile)

        # Assert
        assert tile_is_at_right_edge == right
        assert tile_is_at_bottom_edge == bottom

    def test_detect_corrupt_edges(self, level: SvsTiledImage):
        # Arrange

        # Act
        is_corrupt = level._detect_corrupt_edges()

        # Assert
        assert is_corrupt == (False, False)

    def test_photometric_interpretation(self, level: SvsTiledImage):
        # Arrange

        # Act
        photometric_interpretatation = level.photometric_interpretation

        # Assert
        assert photometric_interpretatation == PHOTOMETRIC.RGB

    def test_subsampling(self, level: SvsTiledImage):
        # Arrange

        # Act
        subsampling = level.subsampling

        # Assert
        assert subsampling == (1, 1)

    def test_sumples_per_pixel(self, level: SvsTiledImage):
        # Arrange

        # Act
        samples_per_pixel = level.samples_per_pixel

        # Assert
        assert samples_per_pixel == 3

    def test_metadata_magnification(self, tiler: SvsTiler):
        # Arrange

        # Act
        magnification = tiler.metadata.magnification

        # Assert
        assert magnification == 20.0

    def test_metadata_acquisition_datetime(self, tiler: SvsTiler):
        # Arrange

        # Act
        acquisition_datetime = tiler.metadata.acquisition_datetime

        # Assert
        assert acquisition_datetime == datetime(2009, 12, 29, 9, 59, 15)

    def test_get_label(self, tiler: SvsTiler):
        # Arrange

        # Act
        label = tiler.get_label()
        tile = label.get_tile((0, 0))

        # Assert: the lzw strips are decoded into the whole image
        assert label.compression == COMPRESSION.NONE
        assert len(tile) == label.image_size.area * label.samples_per_pixel
        assert tile == label.get_decoded_tile((0, 0)).tobytes()

    def test_get_overview(self, tiler: SvsTiler):
        # Arrange

        # Act
        overview = tiler.get_overview().get_tile((0, 0))

        # Assert
        assert md5(overview).hexdigest() == "d86fd151ca748e3828c6384b313b6457"

    def test_get_thumbnail(self, tiler: SvsTiler):
        # Arrange

        # Act
        thumbnail = tiler.get_thumbnail().get_tile((0, 0))

        # Assert
        assert md5(thumbnail).hexdigest() == "cbaf09353eca357c59b34122172cea09"

    def test_compressed_size(self, level: LevelTiffImage):
        # Arrange

        # Act
        compressed_size = level.compressed_size

        # Assert
        assert compressed_size == 163831603

    @pytest.mark.parametrize(
        ["level", "expected_size"],
        [
            (0, SizeMm(0.000499, 0.000499)),
            (1, SizeMm(0.001996, 0.001996)),
            (2, SizeMm(0.007984, 0.007984)),
        ],
    )
    def test_pixel_spacing(self, tiler: SvsTiler, level: int, expected_size: SizeMm):
        # Arrange
        base_level = tiler.get_level(level)

        # Act
        base_pixel_spacing = base_level.pixel_spacing

        # Assert
        assert base_pixel_spacing == expected_size

    def test_thumbnail_pixel_spacing(self, tiler: SvsTiler):
        # Arrange

        # Act
        thumbnail_pixel_spacing = tiler.get_thumbnail().pixel_spacing

        # Assert
        assert thumbnail_pixel_spacing == SizeMm(0.022416015625, 0.022416015625)

    def test_focal_planes(self, tiler: SvsTiler):
        # Arrange

        # Act
        focal_planes = set([level.focal_plane for level in tiler.levels])

        # Assert
        assert focal_planes == {0}

    def test_focal_planes_z_tiler(self, z_tiler: SvsTiler):
        # Arrange
        expected = {0.0, 0.9, 2.7, 3.6, 1.8, 4.5, 5.4}

        # Act
        focal_planes = set([level.focal_plane for level in z_tiler.levels])

        # Assert
        assert focal_planes == expected


@pytest.mark.unittest
class TestSvsCorruptEdgeDetection:
    @staticmethod
    def level(decoy: Decoy, tiled: Size, zero_indices: set):
        """An svs level of `tiled` tiles where `zero_indices` have no data."""
        count = tiled.width * tiled.height
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.compression).then_return(COMPRESSION.JPEG)
        decoy.when(page.photometric).then_return(PHOTOMETRIC.YCBCR)
        decoy.when(page.imagewidth).then_return(tiled.width)
        decoy.when(page.imagelength).then_return(tiled.height)
        decoy.when(page.is_tiled).then_return(True)
        decoy.when(page.tilewidth).then_return(1)
        decoy.when(page.tilelength).then_return(1)
        decoy.when(page.jpegtables).then_return(None)
        decoy.when(page.description).then_return("")
        decoy.when(page.dataoffsets).then_return(tuple(range(count)))
        decoy.when(page.databytecounts).then_return(
            tuple(0 if index in zero_indices else 1 for index in range(count))
        )
        return SvsTiledImage(
            page,
            decoy.mock(cls=OpenTileFile),
            Size(tiled.width, tiled.height),
            SizeMm(0.25, 0.25),
            parent=decoy.mock(cls=SvsTiledImage),
        )

    def test_corrupt_corner_tile_is_detected(self, decoy: Decoy):
        # Arrange
        # The corner belongs to both edges but was excluded from each, so a
        # level whose only zero length frame is the corner looked intact.
        tiled = Size(4, 3)
        corner = tiled.width * tiled.height - 1

        # Act
        level = self.level(decoy, tiled, {corner})

        # Assert
        assert level.right_edge_corrupt
        assert level.bottom_edge_corrupt

    def test_intact_level_is_not_corrupt(self, decoy: Decoy):
        # Arrange

        # Act
        level = self.level(decoy, Size(4, 3), set())

        # Assert
        assert not level.right_edge_corrupt
        assert not level.bottom_edge_corrupt

    def test_single_row_level_edge_is_detected(self, decoy: Decoy):
        # Arrange
        # A one tile high level gave an empty right edge region, so nothing was
        # ever checked.
        tiled = Size(4, 1)

        # Act
        level = self.level(decoy, tiled, {tiled.width - 1})

        # Assert
        assert level.right_edge_corrupt
