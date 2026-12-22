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

from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import tifffile
from imagecodecs import jpeg_decode, jpeg_encode
from PIL import Image
from tifffile import COMPRESSION, PHOTOMETRIC

from opentile import OpenTile
from opentile.exceptions import UnsupportedFileError
from opentile.file import OpenTileFile
from opentile.tiff_image_bases import BaseTiffImage, StripedAssociatedImage
from tests.filepaths import (
    argos_file_path,
    huron_file_path,
    leica_scn_file_path,
    mikroscan_file_path,
    motic_file_path,
    ndpi_file_path,
    ndpi_jpegxr_file_path,
    philips_file_path,
    qptiff_file_path,
    qptiff_fluorescence_file_path,
    svs_file_path,
    ventana_file_path,
)

RGB = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)


def write_page(path: Path, data: np.ndarray = RGB, **options: Any) -> Path:
    tifffile.imwrite(path, data, **{"photometric": "rgb", **options})
    return path


def encode_jpeg_with_restart_markers(data: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, "JPEG", quality=95, restart_marker_blocks=2)
    return buffer.getvalue()


def split_jpeg_tables(jpeg: bytes) -> tuple[bytes, bytes]:
    """Split a jpeg into its tables and the abbreviated jpeg that uses them."""
    start_of_image, end_of_image = jpeg[:2], jpeg[-2:]
    tables, frame = bytearray(start_of_image), bytearray(start_of_image)
    position = 2
    # Up to the start of scan, after which the rest is the scan.
    while jpeg[position + 1] != 0xDA:
        length = int.from_bytes(jpeg[position + 2 : position + 4], "big")
        segment = jpeg[position : position + 2 + length]
        # Quantization and huffman tables.
        (tables if segment[1] in (0xDB, 0xC4) else frame).extend(segment)
        position += len(segment)
    return bytes(tables) + end_of_image, bytes(frame) + jpeg[position:]


def write_jpeg_strip_page(
    path: Path, strip: bytes, tables: Optional[bytes] = None
) -> Path:
    """Write an RGB sized page holding the already encoded jpeg as its only strip."""
    extra_tags = [] if tables is None else [(347, 7, len(tables), tables, True)]
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            iter([strip]),
            shape=RGB.shape,
            dtype=RGB.dtype,
            photometric="ycbcr",
            subsampling=(2, 2),
            compression="jpeg",
            rowsperstrip=RGB.shape[0],
            extratags=extra_tags,
        )
    return path


@pytest.mark.unittest
class TestSingleTileImages:
    def test_several_lzw_strips_are_served_decoded(self, tmp_path: Path):
        # Arrange
        path = write_page(tmp_path / "lzw.tif", compression="lzw", rowsperstrip=8)

        with OpenTileFile(path) as file:
            image = StripedAssociatedImage(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert tile == RGB.tobytes()
            assert list(image.get_all_tiles(raw=True)) == [tile]

    @pytest.mark.parametrize(
        ["compression", "expected_compression"],
        [("lzw", COMPRESSION.LZW), ("zlib", COMPRESSION.ADOBE_DEFLATE)],
    )
    def test_single_strip_is_served_as_stored(
        self, tmp_path: Path, compression: str, expected_compression: COMPRESSION
    ):
        # Arrange
        path = write_page(
            tmp_path / "strip.tif", compression=compression, rowsperstrip=48
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)
            stored = file.read(page.dataoffsets[0], page.databytecounts[0])

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == expected_compression
            assert tile == stored

    def test_several_uncompressed_big_endian_strips_are_served_in_native_order(
        self, tmp_path: Path
    ):
        # Arrange
        data = (np.arange(64 * 48) * 7).astype(np.uint16).reshape(48, 64)
        path = write_page(
            tmp_path / "big_endian.tif",
            data,
            photometric="minisblack",
            byteorder=">",
            rowsperstrip=8,
        )

        with OpenTileFile(path) as file:
            image = StripedAssociatedImage(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert tile == data.tobytes()

    @pytest.mark.parametrize(
        "options",
        [
            {"byteorder": ">"},
            {"byteorder": ">", "tile": (64, 64)},
            {"bitspersample": 12},
            {"bitspersample": 1},
        ],
    )
    def test_uncompressed_data_that_is_not_the_pixels_is_served_decoded(
        self, tmp_path: Path, options: dict[str, Any]
    ):
        # Arrange: a single strip or tile
        data = (np.arange(64 * 48) * 7 % 4096).astype(np.uint16).reshape(48, 64)
        if options.get("bitspersample") == 1:
            data = data % 3 == 0
        path = write_page(
            tmp_path / "stored.tif", data, photometric="minisblack", **options
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            assert len(page.dataoffsets) == 1
            image = StripedAssociatedImage(page, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert image.tile_size == image.image_size
            assert tile == data.tobytes()

    @pytest.mark.parametrize("rows_per_strip", [48, 8])
    def test_samples_of_differing_bit_depths_raise(
        self, tmp_path: Path, rows_per_strip: int
    ):
        # Arrange: the writer can not pack samples, so the tag is changed afterwards
        path = write_page(tmp_path / "rgb565.tif", rowsperstrip=rows_per_strip)
        with tifffile.TiffFile(path, mode="r+") as tiff:
            tiff.pages.first.tags["BitsPerSample"].overwrite((5, 6, 5))

        # Act, Assert
        with OpenTileFile(path) as file, pytest.raises(UnsupportedFileError):
            StripedAssociatedImage(file.tiff.pages.first, file)

    def test_single_uncompressed_strip_of_native_pixels_is_served_as_stored(
        self, tmp_path: Path
    ):
        # Arrange
        data = (np.arange(64 * 48) * 7).astype(np.uint16).reshape(48, 64)
        path = write_page(
            tmp_path / "native.tif", data, photometric="minisblack", byteorder="<"
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)
            stored = file.read(page.dataoffsets[0], page.databytecounts[0])

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert tile == stored == data.tobytes()

    @pytest.mark.parametrize("compression", [None, "zlib"])
    def test_several_tiles_are_served_decoded_as_one_tile(
        self, tmp_path: Path, compression: Optional[str]
    ):
        # Arrange
        data = np.tile(RGB, (2, 1, 1))
        path = write_page(
            tmp_path / "tiled.tif", data, compression=compression, tile=(32, 32)
        )

        with OpenTileFile(path) as file:
            image = StripedAssociatedImage(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert image.tiled_size.to_tuple() == (1, 1)
            assert image.tile_size == image.image_size
            assert tile == data.tobytes()

    @pytest.mark.parametrize(
        ["compression", "expected_compression"],
        [(None, COMPRESSION.NONE), ("zlib", COMPRESSION.ADOBE_DEFLATE)],
    )
    def test_single_tile_larger_than_image_is_served_as_stored(
        self,
        tmp_path: Path,
        compression: Optional[str],
        expected_compression: COMPRESSION,
    ):
        # Arrange
        path = write_page(
            tmp_path / "tiled.tif", compression=compression, tile=(64, 64)
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)
            stored = file.read(page.dataoffsets[0], page.databytecounts[0])

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert tile == stored
            assert image.tile_size.to_tuple() == (64, 64)
            assert image.compression == expected_compression

    def test_single_jpeg_strip_with_restart_markers_is_served_as_stored(
        self, tmp_path: Path
    ):
        # Arrange
        stored = encode_jpeg_with_restart_markers(RGB)
        assert b"\xff\xd0" in stored
        path = write_jpeg_strip_page(tmp_path / "jpeg.tif", stored)

        with OpenTileFile(path) as file:
            image = StripedAssociatedImage(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.JPEG
            assert tile == stored

    def test_single_jpeg_strip_is_served_with_the_tables_of_the_page(
        self, tmp_path: Path
    ):
        # Arrange
        jpeg = encode_jpeg_with_restart_markers(RGB)
        tables, strip = split_jpeg_tables(jpeg)
        path = write_jpeg_strip_page(tmp_path / "jpeg.tif", strip, tables)

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            assert page.jpegtables == tables
            image = StripedAssociatedImage(page, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert np.array_equal(jpeg_decode(tile), jpeg_decode(jpeg))

    def test_several_jpeg_strips_are_joined_into_one_jpeg(self, tmp_path: Path):
        # Arrange: strips of a whole number of mcus, as the tiff standard requires
        colour = np.full_like(RGB, (200, 50, 100))
        path = write_page(
            tmp_path / "jpeg.tif", colour, compression="jpeg", rowsperstrip=16
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            assert len(page.dataoffsets) > 1
            image = StripedAssociatedImage(page, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert: one jpeg of the whole image
            error = np.abs(jpeg_decode(tile).astype(int) - colour)
            assert error.max() < 4
            assert image.compression == COMPRESSION.JPEG
            assert image.tiled_size.to_tuple() == (1, 1)
            assert list(image.get_all_tiles(raw=True)) == [tile]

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
    ):
        # Arrange
        noise = np.random.default_rng(0).integers(0, 256, RGB.shape, np.uint8)
        noise[16:] //= 8
        strips = []
        for top in range(0, noise.shape[0], 16):
            buffer = BytesIO()
            Image.fromarray(noise[top : top + 16]).save(
                buffer, "JPEG", subsampling=0, **options
            )
            strips.append(buffer.getvalue())
        path = tmp_path / "strips.tif"
        with tifffile.TiffWriter(path) as writer:
            writer.write(
                iter(strips),
                shape=noise.shape,
                dtype=noise.dtype,
                photometric="ycbcr",
                subsampling=(1, 1),
                compression="jpeg",
                rowsperstrip=16,
            )
        expected = np.concatenate([jpeg_decode(strip) for strip in strips])

        with OpenTileFile(path) as file:
            image = StripedAssociatedImage(file.tiff.pages.first, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert np.array_equal(jpeg_decode(tile), expected)

    def test_several_jpeg_tiles_are_joined_into_one_jpeg(self, tmp_path: Path):
        # Arrange: tiles past the right and bottom edge of the image, without chroma
        # subsampling, as that is upsampled differently across tiles than within one
        data = np.random.default_rng(0).integers(0, 256, (80, 72, 3), np.uint8)
        path = write_page(
            tmp_path / "jpeg.tif",
            data,
            photometric="ycbcr",
            subsampling=(1, 1),
            compression="jpeg",
            tile=(32, 32),
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert: the pixels of the stored tiles, unchanged
            assert np.array_equal(jpeg_decode(tile), page.asarray())
            assert image.compression == COMPRESSION.JPEG
            assert image.tiled_size.to_tuple() == (1, 1)
            assert image.tile_size == image.image_size

    def test_jpeg_tiles_that_can_not_be_joined_are_served_decoded(self, tmp_path: Path):
        # Arrange: tiles with quantization tables of their own
        tiles = [
            bytes(jpeg_encode(np.full((32, 32, 3), 128, np.uint8), level=level))
            for level in (95, 50)
        ]
        path = tmp_path / "jpeg.tif"
        with tifffile.TiffWriter(path) as writer:
            writer.write(
                iter(tiles),
                shape=(32, 64, 3),
                dtype=np.uint8,
                photometric="ycbcr",
                subsampling=(2, 2),
                compression="jpeg",
                tile=(32, 32),
            )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)

            # Act
            tile = image.get_tile((0, 0))

            # Assert
            assert image.compression == COMPRESSION.NONE
            assert image.photometric_interpretation == PHOTOMETRIC.RGB
            assert tile == page.asarray().tobytes()

    @pytest.mark.parametrize("compression", [None, "lzw", "jpeg"])
    def test_planar_separate_samples_are_served_interleaved(
        self, tmp_path: Path, compression: Optional[str]
    ):
        # Arrange
        path = write_page(
            tmp_path / "planar.tif",
            np.moveaxis(RGB, -1, 0),
            planarconfig="separate",
            compression=compression,
            rowsperstrip=8,
        )

        with OpenTileFile(path) as file:
            page = file.tiff.pages.first
            image = StripedAssociatedImage(page, file)
            # What was written, but for the loss of jpeg.
            expected = np.moveaxis(page.asarray(), 0, -1)

            # Act
            decoded = image.get_decoded_tile((0, 0))
            tile = image.get_tile((0, 0))

            # Assert
            assert np.array_equal(decoded, expected)
            assert tile == expected.tobytes()
            assert image.compression == COMPRESSION.NONE

    @pytest.mark.parametrize(
        "file_path",
        [
            svs_file_path,
            motic_file_path,
            ndpi_file_path,
            ndpi_jpegxr_file_path,
            philips_file_path,
            ventana_file_path,
            huron_file_path,
            leica_scn_file_path,
            mikroscan_file_path,
            qptiff_file_path,
            qptiff_fluorescence_file_path,
            argos_file_path,
        ],
    )
    def test_tile_of_associated_image_is_what_compression_says(self, file_path: Path):
        # Arrange
        if not file_path.exists():
            pytest.skip(f"{file_path} test file not found, skipping")
        with OpenTile.open(file_path) as tiler:
            images = [*tiler.labels, *tiler.overviews, *tiler.thumbnails]
            assert images

            for image in images:
                assert isinstance(image, BaseTiffImage)

                # Act
                tile = image.get_tile((0, 0))

                # Assert
                if image.compression == COMPRESSION.NONE:
                    assert tile == image.get_decoded_tile((0, 0)).tobytes(), image
                # Only jpeg strips and tiles can be joined into a compressed tile.
                if (
                    image.tiled_size.area == 1
                    and len(image._page.dataoffsets) > 1
                    and image.compression != COMPRESSION.JPEG
                ):
                    assert image.compression == COMPRESSION.NONE, image
