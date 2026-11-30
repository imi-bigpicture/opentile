#    Copyright 2022-2023 SECTRA AB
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

import sys
from hashlib import md5
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Optional, cast

import numpy as np
import pytest
import tifffile
from decoy import Decoy
from PIL import Image
from tifffile import COMPRESSION, PHOTOMETRIC, TiffPage

from opentile.exceptions import UnsupportedFileError
from opentile.formats import OmeTiffTiler
from opentile.formats.ome.ome_tiff_image import (
    OmeTiffOneFrameImage,
    OmeTiffStripedImage,
)
from opentile.geometry import Size, SizeMm
from opentile.jpeg import JpegConcatenateError
from opentile.tiff_image import LevelTiffImage
from tests.filepaths import ome_tiff_file_path
from tests.test_single_tile_images import split_jpeg_tables

PIXEL_SIZE = {
    "PhysicalSizeX": 0.5,
    "PhysicalSizeXUnit": "µm",
    "PhysicalSizeY": 0.5,
    "PhysicalSizeYUnit": "µm",
}


def gradient(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return np.dstack([x % 256, y % 256, (x + y) // 2 % 256]).astype(np.uint8)


def write_jpeg_strip_level(
    path: Path, height: int, width: int, rows_per_strip: int, **options: Any
) -> Path:
    tifffile.imwrite(
        path,
        gradient(height, width),
        photometric="rgb",
        compression="jpeg",
        subsampling=(1, 1),
        rowsperstrip=rows_per_strip,
        metadata={"axes": "YXS", **PIXEL_SIZE},
        **options,
    )
    return path


def encode_jpeg(data: np.ndarray, **options: Any) -> bytes:
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, "JPEG", subsampling=0, **options)
    return buffer.getvalue()


def write_encoded_strip_level(
    path: Path, data: np.ndarray, rows_per_strip: int, *strip_options: dict[str, Any]
) -> Path:
    """Write a level with each strip of the data encoded as a jpeg of its own, taking
    the encoding options in turn."""
    strips = [
        encode_jpeg(
            data[top : top + rows_per_strip],
            **strip_options[index % len(strip_options)],
        )
        for index, top in enumerate(range(0, data.shape[0], rows_per_strip))
    ]
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            iter(strips),
            shape=data.shape,
            dtype=data.dtype,
            photometric="ycbcr",
            subsampling=(1, 1),
            compression="jpeg",
            rowsperstrip=rows_per_strip,
            metadata={"axes": "YXS", **PIXEL_SIZE},
        )
    # The writer rounds the recorded strip height up to whole mcus.
    with tifffile.TiffFile(path, mode="r+") as tiff:
        tiff.pages.first.tags["RowsPerStrip"].overwrite(rows_per_strip)
    return path


@pytest.fixture()
def tiler():
    try:
        with OmeTiffTiler(ome_tiff_file_path) as tiler:
            yield tiler
    except FileNotFoundError:
        pytest.skip("Ome tiff test file not found, skipping")


@pytest.fixture(scope="session")
def striped_ome_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # A generated 3-plane, strip-stored (uncompressed) OME z-stack, small enough to
    # write on the fly so the strip-stored path is covered without a large fixture file.
    path = tmp_path_factory.mktemp("ome") / "zstack.ome.tiff"
    # distinct value per plane so tiles from different focal planes differ
    data = np.zeros((3, 600, 700, 3), dtype=np.uint8)
    for z in range(3):
        data[z] = z * 40
    tifffile.imwrite(
        path,
        data,
        photometric="rgb",
        compression=None,  # uncompressed -> strip-stored
        rowsperstrip=64,
        metadata={
            "axes": "ZYXS",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeZ": 2.0,
            "PhysicalSizeZUnit": "µm",
        },
    )
    return path


@pytest.fixture()
def striped_ome_tiler(striped_ome_path: Path):
    with OmeTiffTiler(striped_ome_path) as tiler:
        yield tiler


@pytest.fixture()
def level(tiler: OmeTiffTiler):
    yield tiler.get_level(0)


@pytest.mark.unittest
class TestOmeTiffTiler:
    @pytest.mark.parametrize(
        ["tile_point", "hash"],
        [
            ((0, 0), "646c70833b30aab095950424b59a0cf7"),
            ((20, 20), "4c37c335b697aaf1550f77fd9e367f69"),
        ],
    )
    def test_get_tile(
        self, level: LevelTiffImage, tile_point: tuple[int, int], hash: str
    ):
        # Arrange

        # Act
        tile = level.get_tile(tile_point)

        # Assert
        assert md5(tile).hexdigest() == hash

    def test_photometric_interpretation(self, level: LevelTiffImage):
        # Arrange

        # Act
        photometric_interpretation = level.photometric_interpretation

        # Assert
        assert photometric_interpretation == PHOTOMETRIC.YCBCR

    def test_subsampling(self, level: LevelTiffImage):
        # Arrange

        # Act
        subsampling = level.subsampling

        # Assert
        assert subsampling == (2, 2)

    def test_sumples_per_pixel(self, level: LevelTiffImage):
        # Arrange

        # Act
        samples_per_pixel = level.samples_per_pixel

        # Assert
        assert samples_per_pixel == 3

    def test_compressed_size(self, level: LevelTiffImage):
        # Arrange

        # Act
        compressed_size = level.compressed_size

        # Assert
        assert compressed_size == 104115549

    @pytest.mark.parametrize(
        ["level", "expected_size"],
        [
            (0, SizeMm(0.000499, 0.000499)),
            (1, SizeMm(0.001996, 0.001996)),
            (2, SizeMm(0.007984, 0.007984)),
        ],
    )
    def test_pixel_spacing(
        self, tiler: OmeTiffTiler, level: int, expected_size: SizeMm
    ):
        # Arrange
        base_level = tiler.get_level(level)

        # Act
        base_pixel_spacing = base_level.pixel_spacing

        # Assert
        assert base_pixel_spacing == expected_size


class TestOmeTiffStripedImage:
    """Unit tests for the strip-stored (uncompressed) OME level image, exercised
    without a fixture file by injecting a decoded array."""

    def _make_image(self, decoy: Decoy, image: np.ndarray) -> OmeTiffStripedImage:
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.photometric).then_return(PHOTOMETRIC.RGB)
        decoy.when(page.bitspersample).then_return(8)
        decoy.when(page.compression).then_return(COMPRESSION.NONE)
        striped = OmeTiffStripedImage.__new__(OmeTiffStripedImage)
        striped._page = page
        striped._image_size = Size(image.shape[1], image.shape[0])
        striped._tile_size = Size(8, 8)
        striped._decoded_image = image  # bypass the cached asarray
        return striped

    def test_full_tile_returns_region(self, decoy: Decoy) -> None:
        # Arrange
        image = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
        striped = self._make_image(decoy, image)

        # Act
        tile = striped.get_decoded_tile((0, 0))

        # Assert
        assert tile.shape == (8, 8, 3)
        assert np.array_equal(tile, image[0:8, 0:8])

    def test_edge_tile_is_padded_with_fill_value(self, decoy: Decoy) -> None:
        # Arrange
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        striped = self._make_image(decoy, image)

        # Act
        tile = striped.get_decoded_tile((1, 1))  # only [8:10, 8:10] is real

        # Assert
        assert tile.shape == (8, 8, 3)
        assert np.array_equal(tile[0:2, 0:2], image[8:10, 8:10])
        assert np.all(tile[2:, :] == 255)  # RGB uint8 fill is white
        assert np.all(tile[:, 2:] == 255)

    def test_get_tile_is_raw_bytes_of_decoded(self, decoy: Decoy) -> None:
        # Arrange
        image = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
        striped = self._make_image(decoy, image)

        # Act
        raw = striped.get_tile((1, 1))

        # Assert
        assert raw == striped.get_decoded_tile((1, 1)).tobytes()

    def test_tile_outside_image_raises(self, decoy: Decoy) -> None:
        # Arrange
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        striped = self._make_image(decoy, image)

        # Act, Assert
        with pytest.raises(ValueError):
            striped.get_decoded_tile((2, 0))  # tiled_size is (2, 2)

    @pytest.mark.parametrize(
        "page_compression",
        [COMPRESSION.NONE, COMPRESSION.LZW, COMPRESSION.ADOBE_DEFLATE],
    )
    def test_compression_is_none_for_raw_tiles(
        self, decoy: Decoy, page_compression: COMPRESSION
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.compression).then_return(page_compression)
        striped = OmeTiffStripedImage.__new__(OmeTiffStripedImage)
        striped._page = page

        # Act, Assert
        assert striped.compression == COMPRESSION.NONE
        assert striped.encoded_info is None


@pytest.mark.unittest
class TestOmeTiffStripedTiler:
    """Integration tests against a generated strip-stored (uncompressed) OME z-stack."""

    def test_levels_are_striped_images(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange

        # Act
        levels = striped_ome_tiler.levels

        # Assert
        assert all(isinstance(level, OmeTiffStripedImage) for level in levels)

    def test_focal_planes(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange

        # Act
        focal_planes = sorted({level.focal_plane for level in striped_ome_tiler.levels})

        # Assert: one focal plane per z, spaced by the 2.0 um physical z size
        assert focal_planes == [0.0, 2.0, 4.0]

    def test_single_optical_path(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange

        # Act
        optical_paths = {level.optical_path for level in striped_ome_tiler.levels}

        # Assert: rgb is folded into the sample axis, so there is one optical path
        assert optical_paths == {"0"}

    def test_mpp(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange
        level = cast(OmeTiffStripedImage, striped_ome_tiler.get_level(0))

        # Act
        mpp = level.mpp

        # Assert
        assert mpp == SizeMm(0.5, 0.5)

    def test_get_decoded_tile_shape(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange
        level = striped_ome_tiler.get_level(0)

        # Act
        tile = level.get_decoded_tile((0, 0))

        # Assert
        assert tile.shape == (
            level.tile_size.height,
            level.tile_size.width,
            level.samples_per_pixel,
        )

    def test_get_tile_is_raw_bytes_of_decoded(self, striped_ome_tiler: OmeTiffTiler):
        # Arrange
        level = striped_ome_tiler.get_level(0)

        # Act, Assert
        assert level.get_tile((0, 0)) == level.get_decoded_tile((0, 0)).tobytes()

    @pytest.mark.parametrize("compression", ["lzw", "zlib"])
    def test_compressed_striped_level_reports_uncompressed(
        self, tmp_path: Path, compression: str
    ) -> None:
        # Arrange
        path = tmp_path / f"striped_{compression}.ome.tiff"
        data = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        tifffile.imwrite(
            path,
            data,
            photometric="rgb",
            compression=compression,
            rowsperstrip=16,
            metadata={
                "axes": "YXS",
                "PhysicalSizeX": 0.5,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": 0.5,
                "PhysicalSizeYUnit": "µm",
            },
        )

        # Act
        with OmeTiffTiler(path, tile_size=16) as tiler:
            level = tiler.get_level(0)
            tile = level.get_tile((0, 0))
            decoded = level.get_decoded_tile((0, 0))

            # Assert
            assert isinstance(level, OmeTiffStripedImage)
            assert level.compression == COMPRESSION.NONE
            assert tile == decoded.tobytes()
            assert list(level.get_all_tiles(raw=True)) == list(level.get_all_tiles())

    def test_planar_separate_striped_level(self, tmp_path: Path) -> None:
        # Arrange
        path = tmp_path / "planar.ome.tiff"
        data = (np.arange(40 * 48 * 3) % 251).astype(np.uint8).reshape(40, 48, 3)
        tifffile.imwrite(
            path,
            np.moveaxis(data, -1, 0),
            photometric="rgb",
            planarconfig="separate",
            compression="zlib",
            rowsperstrip=16,
            metadata={"axes": "SYX", **PIXEL_SIZE},
        )

        # Act
        with OmeTiffTiler(path, tile_size=32) as tiler:
            tile = tiler.get_level(0).get_decoded_tile((0, 0))

        # Assert
        assert np.array_equal(tile, data[:32, :32])

    @pytest.mark.parametrize("compression", [None, "jpeg"])
    def test_planar_separate_tiled_level_raises(
        self, tmp_path: Path, compression: Optional[str]
    ) -> None:
        # Arrange
        path = tmp_path / "planar.ome.tiff"
        tifffile.imwrite(
            path,
            np.moveaxis(gradient(48, 64), -1, 0),
            photometric="rgb",
            planarconfig="separate",
            compression=compression,
            tile=(32, 32),
            metadata={"axes": "SYX", **PIXEL_SIZE},
        )

        # Act, Assert
        with (
            OmeTiffTiler(path, tile_size=32) as tiler,
            pytest.raises(UnsupportedFileError),
        ):
            tiler.get_level(0)

    @pytest.mark.parametrize(
        ["height", "width", "options"],
        [
            (200, 304, {}),
            (203, 301, {}),
            (200, 304, {"compressionargs": {"outcolorspace": "rgb"}}),
        ],
    )
    def test_jpeg_strips_are_joined_and_cropped(
        self, tmp_path: Path, height: int, width: int, options: dict[str, Any]
    ) -> None:
        # Arrange
        path = write_jpeg_strip_level(
            tmp_path / "strips.ome.tiff", height, width, 16, **options
        )
        stored = tifffile.imread(path)

        with OmeTiffTiler(path, tile_size=64) as tiler:
            level = tiler.get_level(0)

            # Act
            tiles = {
                (x, y): level.get_decoded_tile((x, y))
                for x in range(level.tiled_size.width)
                for y in range(level.tiled_size.height)
            }

            # Assert - without subsampling, lossless crops decode to the stored pixels
            assert isinstance(level, OmeTiffOneFrameImage)
            assert level.compression == COMPRESSION.JPEG
            assert level.image_size == Size(width, height)
            for (x, y), tile in tiles.items():
                region = stored[y * 64 :, x * 64 :][:64, :64]
                assert np.array_equal(
                    tile[: region.shape[0], : region.shape[1]], region
                )

    @pytest.mark.parametrize("rows_per_strip", [16, 48])
    def test_jpeg_strips_using_the_tables_of_the_page_are_joined(
        self, tmp_path: Path, rows_per_strip: int
    ) -> None:
        # Arrange
        data = gradient(48, 64)
        split = [
            split_jpeg_tables(encode_jpeg(data[top : top + rows_per_strip]))
            for top in range(0, 48, rows_per_strip)
        ]
        tables = split[0][0]
        path = tmp_path / "strips.ome.tiff"
        with tifffile.TiffWriter(path) as writer:
            writer.write(
                iter([strip for _, strip in split]),
                shape=data.shape,
                dtype=data.dtype,
                photometric="ycbcr",
                subsampling=(1, 1),
                compression="jpeg",
                rowsperstrip=rows_per_strip,
                extratags=[(347, 7, len(tables), tables, True)],
                metadata={"axes": "YXS", **PIXEL_SIZE},
            )

        with OmeTiffTiler(path, tile_size=32) as tiler:
            level = tiler.get_level(0)

            # Act
            tile = level.get_decoded_tile((1, 0))

            # Assert
            assert isinstance(level, OmeTiffOneFrameImage)
            assert np.array_equal(tile, tifffile.imread(path)[:32, 32:64])

    @pytest.mark.parametrize(
        "options",
        [
            # Huffman tables optimized for each strip.
            {"optimize": True},
            {"restart_marker_blocks": 2},
        ],
    )
    def test_jpeg_strips_with_own_scan_layout_are_joined(
        self, tmp_path: Path, options: dict[str, Any]
    ) -> None:
        # Arrange
        data = np.random.default_rng(0).integers(0, 256, (48, 64, 3), np.uint8)
        data[16:] //= 8
        path = write_encoded_strip_level(
            tmp_path / "strips.ome.tiff", data, 16, options
        )

        with OmeTiffTiler(path, tile_size=32) as tiler:
            level = tiler.get_level(0)

            # Act
            tile = level.get_decoded_tile((1, 0))

            # Assert
            assert isinstance(level, OmeTiffOneFrameImage)
            assert np.array_equal(tile, tifffile.imread(path)[:32, 32:64])

    def test_jpeg_strips_too_long_for_a_restart_interval_are_joined(
        self, tmp_path: Path
    ) -> None:
        # Arrange
        path = write_jpeg_strip_level(tmp_path / "strips.ome.tiff", 520, 40000, 512)

        with OmeTiffTiler(path, tile_size=64) as tiler:
            level = tiler.get_level(0)

            # Act
            tile = level.get_decoded_tile((1, 8))

            # Assert
            assert isinstance(level, OmeTiffOneFrameImage)
            assert np.array_equal(tile[:8], tifffile.imread(path)[512:, 64:128])

    @pytest.mark.parametrize(
        ["rows_per_strip", "strip_options"],
        [
            # A strip ends within a mcu.
            (12, [{}]),
            # Quantization tables of their own.
            (16, [{"quality": 95}, {"quality": 50}]),
        ],
    )
    def test_jpeg_strips_that_can_not_be_joined_raise(
        self,
        tmp_path: Path,
        rows_per_strip: int,
        strip_options: list[dict[str, Any]],
    ) -> None:
        # Arrange
        path = write_encoded_strip_level(
            tmp_path / "strips.ome.tiff",
            gradient(36, 64),
            rows_per_strip,
            *strip_options,
        )

        with OmeTiffTiler(path, tile_size=32) as tiler:
            level = tiler.get_level(0)

            # Act, Assert
            assert level.compression == COMPRESSION.JPEG
            with pytest.raises(JpegConcatenateError):
                level.get_tile((0, 0))

    @pytest.mark.parametrize(
        "resolution",
        [
            # Written without a unit.
            {},
            {"resolution": (50000, 50000), "resolutionunit": "INCH"},
        ],
    )
    def test_pixel_spacing_of_jpeg_level_is_from_ome_metadata(
        self, tmp_path: Path, resolution: dict[str, Any]
    ) -> None:
        # Arrange
        path = tmp_path / "level.ome.tiff"
        tifffile.imwrite(
            path,
            gradient(48, 64),
            photometric="rgb",
            compression="jpeg",
            metadata={"axes": "YXS", **PIXEL_SIZE},
            **resolution,
        )

        with OmeTiffTiler(path, tile_size=32) as tiler:
            # Act
            level = tiler.get_level(0)

            # Assert
            assert isinstance(level, OmeTiffOneFrameImage)
            assert level.mpp == SizeMm(0.5, 0.5)
            assert level.focal_plane == 0.0

    def test_planar_separate_jpeg_level_is_decoded(self, tmp_path: Path) -> None:
        # Arrange
        path = tmp_path / "planar.ome.tiff"
        tifffile.imwrite(
            path,
            np.moveaxis(gradient(48, 64), -1, 0),
            photometric="rgb",
            planarconfig="separate",
            compression="jpeg",
            rowsperstrip=16,
            metadata={"axes": "SYX", **PIXEL_SIZE},
        )
        stored = np.moveaxis(tifffile.imread(path), 0, -1)

        with OmeTiffTiler(path, tile_size=32) as tiler:
            level = tiler.get_level(0)

            # Act
            tile = level.get_decoded_tile((0, 0))

            # Assert
            assert isinstance(level, OmeTiffStripedImage)
            assert level.compression == COMPRESSION.NONE
            assert np.array_equal(tile, stored[:32, :32])


@pytest.mark.unittest
class TestOmeTiffTiledImage:
    @pytest.mark.parametrize("byteorder", ["<", ">"])
    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_uncompressed_tiles_are_served_in_native_byte_order(
        self, tmp_path: Path, byteorder: Literal["<", ">"], dtype: type
    ) -> None:
        # Arrange: two tiles, the second padded past the edge of the image
        path = tmp_path / "tiled.ome.tiff"
        data = (np.arange(64 * 100) * 7).reshape(64, 100).astype(dtype)
        tifffile.imwrite(
            path,
            data,
            photometric="minisblack",
            byteorder=byteorder,
            tile=(64, 64),
            metadata={"axes": "YX", **PIXEL_SIZE},
        )
        padded = np.pad(data, ((0, 0), (0, 28)))
        expected = [padded[:, :64], padded[:, 64:]]
        positions = [(0, 0), (1, 0)]

        with OmeTiffTiler(path, tile_size=64) as tiler:
            level = tiler.get_level(0)

            # Act
            tiles = [level.get_tile(position) for position in positions]
            batch = list(level.get_tiles(positions))
            decoded = [level.get_decoded_tile(position) for position in positions]

            # Assert
            assert level.compression == COMPRESSION.NONE
            assert tiles == [tile.tobytes() for tile in expected]
            assert batch == tiles
            for tile, region in zip(decoded, expected):
                assert np.array_equal(tile, region)
            # Only tiles that are served as stored can be read at a byte range.
            native = "<" if sys.byteorder == "little" else ">"
            assert (level.tile_byte_ranges is None) == (byteorder != native)


@pytest.mark.unittest
class TestOmeTiffAssociatedImages:
    @pytest.mark.parametrize("name", ["label", "thumbnail"])
    @pytest.mark.parametrize(
        "layout", [{"rowsperstrip": 8}, {"tile": (32, 32)}], ids=["strips", "tiles"]
    )
    def test_image_stored_in_several_chunks_is_served_whole(
        self, tmp_path: Path, name: str, layout: dict[str, Any]
    ) -> None:
        # Arrange
        path = tmp_path / "associated.ome.tiff"
        data = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
        with tifffile.TiffWriter(path, ome=True) as writer:
            writer.write(
                data,
                photometric="rgb",
                tile=(32, 32),
                metadata={"axes": "YXS", "Name": "main", **PIXEL_SIZE},
            )
            writer.write(
                data,
                photometric="rgb",
                compression="zlib",
                metadata={"axes": "YXS", "Name": name, **PIXEL_SIZE},
                **layout,
            )

        with OmeTiffTiler(path) as tiler:
            images = tiler.labels if name == "label" else tiler.thumbnails
            image = images[0]

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.tiled_size == Size(1, 1)
            assert image.compression == COMPRESSION.NONE
            assert tile == data.tobytes()
