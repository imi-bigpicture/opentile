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

"""Lossless jpeg handling."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from struct import pack, unpack
from typing import Optional, Union

import opentile_jpeg

from opentile.exceptions import OpenTileError
from opentile.geometry import Size


class JpegProcess(Enum):
    """JPEG coding process, identified by the start-of-frame (SOF) marker."""

    BASELINE = "baseline"  # SOF0
    EXTENDED = "extended"  # SOF1
    PROGRESSIVE = "progressive"  # SOF2
    LOSSLESS = "lossless"  # SOF3
    OTHER = "other"  # differential / arithmetic / unsupported


@dataclass(frozen=True)
class JpegInfo:
    """Properties read from a JPEG frame header (no pixel decoding)."""

    process: JpegProcess
    """The coding process from the SOF marker."""
    bit_depth: int
    """Sample precision in bits (8 or 12)."""
    components: int
    """Number of components."""
    subsampling: Optional[tuple[int, int]]
    """(horizontal, vertical) maximum component sampling factors, or None for a
    single (grayscale) component. (1, 1) means no subsampling."""
    rgb_signalled: bool
    """True if the frame signals RGB (Adobe APP14 transform 0, or R/G/B component
    ids). A False value does not prove the samples are not RGB: RGB samples can
    be stored without any RGB signal, in which case this is False."""
    lossless_predictor: Optional[int]
    """For a lossless (`SOF3`) frame, the predictor selection value from the SOS
    header; None otherwise. Selection value 1 corresponds to JPEG Lossless,
    First-Order Prediction."""

    @property
    def photometric_interpretation(self) -> str:
        """DICOM photometric interpretation of the frame: `MONOCHROME2` for a
        single component, `RGB` if the frame signals RGB, and otherwise
        `YBR_FULL_422`, which describes YCbCr JPEG with any subsampling."""
        if self.components == 1:
            return "MONOCHROME2"
        if self.rgb_signalled:
            return "RGB"
        return "YBR_FULL_422"

    @property
    def mcu_size(self) -> Size:
        """Size in pixels of the minimum coded unit: 8 pixels per maximum sampling
        factor."""
        horizontal, vertical = self.subsampling or (1, 1)
        return Size(8 * horizontal, 8 * vertical)


class JpegTagNotFound(OpenTileError):
    """Raised when expected Jpeg tag was not found."""

    pass


class JpegCropError(OpenTileError, ValueError):
    """Raised when crop operation fails."""

    pass


class JpegConcatenateError(OpenTileError):
    """Raised when scans can not be concatenated."""

    pass


class Jpeg:
    TAGS = {
        "tag marker": 0xFF,
        "start of image": 0xD8,
        "application default header": 0xE0,
        "quantization table": 0xDB,
        "start of frame": 0xC0,
        "huffman table": 0xC4,
        "start of scan": 0xDA,
        "end of image": 0xD9,
        "restart interval": 0xDD,
        "restart mark": 0xD0,
        "padding": 0x00,
    }

    _SOF_MARKERS = frozenset(set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC})
    """Start-of-frame markers (0xC0-0xCF excluding DHT, JPG, and DAC)."""
    _SOF_PROCESSES = {
        0xC0: JpegProcess.BASELINE,
        0xC1: JpegProcess.EXTENDED,
        0xC2: JpegProcess.PROGRESSIVE,
        0xC3: JpegProcess.LOSSLESS,
    }
    _APP14 = 0xEE
    _SOS = 0xDA
    _SOF0 = 0xC0
    _DRI = 0xDD
    _SOF_HEADER_BYTES = 6
    """Bytes of a start-of-frame segment before the per-component triplets:
    precision(1), height(2), width(2), components(1)."""
    _SOF_COMPONENT_BYTES = 3
    """Bytes per start-of-frame component: id(1), sampling(1), quantization table(1)."""
    _RGB_COMPONENT_IDS = (0x52, 0x47, 0x42)  # ascii "R", "G", "B"

    @classmethod
    def info(cls, frame: Union[bytes, bytearray]) -> JpegInfo:
        """Read JPEG properties from a frame header by parsing its markers.

        Only the header is read (SOF, APP14, and, for lossless, the SOS
        predictor); no pixel decoding is performed, so this works for any process
        and bit depth. `rgb_signalled` is True when the frame carries an RGB
        signal: R/G/B component ids in the SOF, or an Adobe APP14 transform of 0.

        Parameters
        ----------
        frame: bytes
            JPEG frame with header.

        Returns
        ----------
        JpegInfo:
            Properties read from the frame header.

        Raises
        ----------
        ValueError:
            If no start-of-frame marker is found.
        """
        sof: Optional[Union[bytes, bytearray]] = None
        sof_marker: Optional[int] = None
        app14_transform: Optional[int] = None
        predictor: Optional[int] = None
        for marker, segment in cls._iter_segments(frame):
            if marker in cls._SOF_MARKERS and sof is None:
                sof_marker, sof = marker, segment
            elif (
                marker == cls._APP14 and len(segment) >= 12 and segment[:5] == b"Adobe"
            ):
                app14_transform = segment[11]
            elif marker == cls._SOS:
                # SOS: Ns(1), then Ns (component, table) pairs, then Ss(1). For a
                # lossless frame the Ss byte is the predictor selection value.
                if not segment:
                    break
                number_of_components = segment[0]
                spectral_start = 1 + number_of_components * 2
                if spectral_start < len(segment):
                    predictor = segment[spectral_start]
                break
        if sof is None or sof_marker is None:
            raise ValueError("No start-of-frame marker found in JPEG frame")

        process = cls._SOF_PROCESSES.get(sof_marker, JpegProcess.OTHER)
        # SOF: precision(1), height(2), width(2), components(1), then per
        # component id(1), sampling(1, H<<4|V), quantization table(1).
        if len(sof) < cls._SOF_HEADER_BYTES:
            raise ValueError("Truncated start-of-frame segment in JPEG frame")
        bit_depth = sof[0]
        components = sof[5]
        if len(sof) < cls._SOF_HEADER_BYTES + components * cls._SOF_COMPONENT_BYTES:
            raise ValueError(
                f"Start-of-frame segment declares {components} components but is too "
                "short to hold them"
            )
        ids = [sof[6 + index * 3] for index in range(components)]
        horizontal = [sof[6 + index * 3 + 1] >> 4 for index in range(components)]
        vertical = [sof[6 + index * 3 + 1] & 0x0F for index in range(components)]
        rgb_signalled = tuple(ids) == cls._RGB_COMPONENT_IDS or app14_transform == 0
        subsampling = None if components <= 1 else (max(horizontal), max(vertical))
        return JpegInfo(
            process=process,
            bit_depth=bit_depth,
            components=components,
            subsampling=subsampling,
            rgb_signalled=rgb_signalled,
            lossless_predictor=predictor if process == JpegProcess.LOSSLESS else None,
        )

    @classmethod
    def _iter_segments(
        cls, frame: Union[bytes, bytearray]
    ) -> Iterator[tuple[int, Union[bytes, bytearray]]]:
        """Yield (marker, segment) for each marker segment in a JPEG frame up to
        and including the start-of-scan, then stop. Standalone markers (SOI, EOI,
        RST, TEM) and padding carry no segment and are skipped."""
        index = 0
        length = len(frame)
        while index + 1 < length:
            if frame[index] != 0xFF:
                index += 1
                continue
            marker = frame[index + 1]
            if marker == 0xFF:
                # Fill byte; re-examine from the next byte.
                index += 1
                continue
            index += 2
            if marker in (0x00, 0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                # Padding or standalone markers (SOI/EOI/RST/TEM): no length.
                continue
            if index + 2 > length:
                return
            segment_length = int.from_bytes(frame[index : index + 2], "big")
            yield marker, frame[index + 2 : index + segment_length]
            if marker == cls._SOS:
                return
            index += segment_length

    @classmethod
    def get_mcu(cls, frame: bytes) -> Size:
        """Return MCU size read from frame header.

        Parameters
        ----------
        frame: bytes
            Frame with header.

        Returns
        ----------
        bytes:
            MCU size in header.
        """
        return cls._mcu_size(opentile_jpeg.header(frame))

    @classmethod
    def concatenate_fragments(cls, fragments: Iterator[bytes], header: bytes) -> bytes:
        """Return frame created by vertically concatenating fragments.

        Parameters
        ----------
        fragments: Iterator[bytes]
            Iterator providing fragments to concatenate.
        header: bytes
            Heaeder for the frame.

        Returns
        ----------
        bytes:
            Concatenated frame in bytes.
        """
        # Collected and joined once, as repeated bytes concatenation is quadratic.
        parts: list[Union[bytes, memoryview]] = [header]
        for fragment_index, fragment in enumerate(fragments):
            # The fragment must end with a marker: a tag marker followed by a
            # non-zero byte. A zero second byte is a stuffed 0xFF00 in the scan
            # data rather than a restart marker or end of image.
            if len(fragment) < 2 or not (
                fragment[-2] == Jpeg.TAGS["tag marker"]
                and fragment[-1] != Jpeg.TAGS["padding"]
            ):
                raise JpegTagNotFound(
                    "Tag for end of scan or restart marker not found in scan"
                )
            parts.append(memoryview(fragment)[:-1])  # Without restart mark index
            parts.append(cls.restart_mark(fragment_index))
        parts.append(cls.end_of_image())
        return b"".join(parts)

    @classmethod
    def concatenate_scans(
        cls,
        scans: Iterator[Union[bytes, bytearray]],
        jpeg_tables: Optional[bytes],
        rgb_colorspace_fix: bool = False,
    ) -> bytes:
        """Return frame created by vertically concatenating scans, without loss. The
        scans must have the same width, sampling and quantization tables, and all but
        the last the same height, of a whole number of mcus.

        The compressed data of the scans is spliced together if their headers differ
        in nothing but the height and they hold no restart markers. Otherwise, e.g.
        for scans with huffman tables of their own, the frame is composed from their
        DCT blocks, which is slower. A single scan is only given the jpeg tables.

        Parameters
        ----------
        scans: Iterator[bytes]
            Iterator providing scans to concatenate.
        jpeg_tables: Optional[bytes]
            Optional jpeg tables to insert.
        rgb_colorspace_fix: bool = False
            If to apply rgb color space fix (for svs files).

        Returns
        ----------
        bytes:
            Concatenated frame in bytes.

        Raises
        ----------
        JpegConcatenateError:
            If the scans can not be concatenated, also if one is empty or not a jpeg.
        """
        frames = [bytes(scan) for scan in scans]
        try:
            return cls._join_frames(frames, jpeg_tables, rgb_colorspace_fix)
        except (ValueError, opentile_jpeg.JpegError, JpegTagNotFound) as exception:
            raise JpegConcatenateError("Concatenation of scans failed.") from exception

    @classmethod
    def concatenate_tiles(
        cls,
        tiles: Sequence[bytes],
        jpeg_tables: Optional[bytes],
        columns: int,
        image_size: Size,
        rgb_colorspace_fix: bool = False,
    ) -> bytes:
        """Return frame created by joining a grid of tiles, without loss. The tiles
        must have the same size, sampling and quantization tables.

        Parameters
        ----------
        tiles: Sequence[bytes]
            The tiles, row by row.
        jpeg_tables: Optional[bytes]
            Optional jpeg tables to insert.
        columns: int
            Number of tiles in a row.
        image_size: Size
            Size of the frame to create. The tiles past it are cropped off.
        rgb_colorspace_fix: bool = False
            If to apply rgb color space fix (for svs files).

        Returns
        ----------
        bytes:
            Joined frame in bytes.

        Raises
        ----------
        JpegConcatenateError:
            If the tiles can not be joined, also if one is empty or not a jpeg.
        """
        try:
            frames = [
                cls._add_jpeg_tables(tile, jpeg_tables, rgb_colorspace_fix)
                for tile in tiles
            ]
            header = opentile_jpeg.header(frames[0])
            return cls._compose(
                frames,
                [(index % columns, index // columns) for index in range(len(frames))],
                Size(header.width, header.height),
                image_size,
            )
        except (ValueError, opentile_jpeg.JpegError, JpegTagNotFound) as exception:
            raise JpegConcatenateError("Concatenation of tiles failed.") from exception

    @classmethod
    def _join_frames(
        cls,
        frames: list[bytes],
        jpeg_tables: Optional[bytes],
        rgb_colorspace_fix: bool,
    ) -> bytes:
        """Return the frames joined as described by `concatenate_scans`."""
        if len(frames) == 1:
            return cls._add_jpeg_tables(frames[0], jpeg_tables, rgb_colorspace_fix)
        headers = [opentile_jpeg.header(frame) for frame in frames]
        scan_size = Size(headers[0].width, headers[0].height)
        if (
            any(header.height != scan_size.height for header in headers[:-1])
            or headers[-1].height > scan_size.height
        ):
            raise JpegConcatenateError("The scans differ in height.")
        image_size = Size(scan_size.width, sum(header.height for header in headers))
        mcu = cls._mcu_size(headers[0])
        if cls._can_splice(frames, scan_size, mcu, image_size.height):
            frame = cls._splice_scans(frames, scan_size.ceil_div(mcu).area, image_size)
            return cls._add_jpeg_tables(frame, jpeg_tables, rgb_colorspace_fix)
        frames = [
            cls._add_jpeg_tables(frame, jpeg_tables, rgb_colorspace_fix)
            for frame in frames
        ]
        content_width = (scan_size.width + mcu.width - 1) // mcu.width * mcu.width
        return cls._compose(
            frames,
            [(0, row) for row in range(len(frames))],
            Size(content_width, scan_size.height),
            image_size,
        )

    @classmethod
    def _can_splice(
        cls, frames: Sequence[bytes], scan_size: Size, mcu: Size, image_height: int
    ) -> bool:
        """Return True if `_splice_scans` gives a correct frame. When in doubt False,
        as the frames can then still be composed."""
        segments = dict(cls._iter_segments(frames[0]))
        first_header = cls._header_segments(frames[0])
        return (
            # Each scan becomes a restart interval, so must end with a whole mcu and
            # not hold more mcus than the interval can. The interval and the height
            # are 16 bit values.
            scan_size.height % mcu.height == 0
            and scan_size.ceil_div(mcu).area <= 0xFFFF
            and image_height <= 0xFFFF
            # A baseline scan of all components, without restart markers of its own.
            and cls._SOF0 in segments
            and segments.get(cls._SOS, b"")[:1] == segments[cls._SOF0][5:6]
            and not any(segments.get(cls._DRI, b""))
            # Only the header of the first frame is kept.
            and all(
                frame.endswith(cls.end_of_image())
                and cls._header_segments(frame) == first_header
                for frame in frames
            )
        )

    @classmethod
    def _splice_scans(
        cls, frames: Sequence[bytes], restart_interval: int, image_size: Size
    ) -> bytes:
        """Return the first frame with the compressed data of the others appended,
        each as a restart interval."""
        spliced = bytearray()
        for index, frame in enumerate(frames):
            scan_start = 0
            if index > 0:
                start_of_scan, length = cls._find_tag(frame, cls.start_of_scan())
                if start_of_scan is None or length is None:
                    raise JpegTagNotFound("Start of scan not found in header")
                scan_start = start_of_scan + length + 2
            spliced += frame[scan_start:-2]
            spliced += b"\xff" + cls.restart_mark(index)
        spliced[-2:] = cls.end_of_image()
        return bytes(cls._manipulate_header(spliced, image_size, restart_interval))

    @classmethod
    def _compose(
        cls,
        frames: Sequence[bytes],
        cells: Sequence[tuple[int, int]],
        content_size: Size,
        image_size: Size,
    ) -> bytes:
        """Return frame composed from the DCT blocks of the complete jpeg frames, each
        placed at its cell of a grid of `content_size`."""
        # The composed frame uses the quantization tables of the first frame.
        decoding_parameters = {
            tuple(
                (marker, segment)
                for marker, segment in cls._header_segments(frame)
                if marker in cls._SOF_MARKERS
                or marker == cls.TAGS["quantization table"]
            )
            for frame in frames
        }
        if len(decoding_parameters) > 1:
            raise JpegConcatenateError(
                "The frames differ in size, sampling or quantization tables."
            )
        return next(
            iter(
                opentile_jpeg.compose(
                    [(frame, x, y) for frame, (x, y) in zip(frames, cells)],
                    content_size.to_tuple(),
                    image_size.to_tuple(),
                    [(0, 0)],
                )
            )
        )

    @classmethod
    def _header_segments(cls, frame: bytes) -> list[tuple[int, bytes]]:
        """Return the marker segments of the frame header, with the height left out of
        the start of frame."""
        return [
            # Start of frame: precision(1), height(2), width(2), components...
            (marker, bytes(segment[:1] + segment[3:]))
            if marker in cls._SOF_MARKERS
            else (marker, bytes(segment))
            for marker, segment in cls._iter_segments(frame)
        ]

    @classmethod
    def _add_jpeg_tables(
        cls, frame: bytes, jpeg_tables: Optional[bytes], rgb_colorspace_fix: bool
    ) -> bytes:
        """Return the frame with the jpeg tables, if any, inserted."""
        if jpeg_tables is None:
            return frame
        prefix, scan_offset = cls.calculate_prefix_and_scan_offset(
            frame, jpeg_tables, rgb_colorspace_fix
        )
        return cls.add_jpeg_prefix(prefix, scan_offset, frame)

    @classmethod
    def fill_frame(cls, frame: bytes, luminance: float) -> bytes:
        """Return frame filled with color from luminance.

        Parameters
        ----------
        frame: bytes
            Frame to fill.
        luminance: float
            Luminance to fill (0: black - 1: white).

        Returns
        ----------
        bytes:
            Frame with constant color from luminance.
        """
        gray_level = round(min(max(luminance, 0.0), 1.0) * 255)
        return opentile_jpeg.fill(frame, gray_level)

    @classmethod
    def crop_multiple(
        cls, frame: bytes, crop_parameters: Sequence[tuple[int, int, int, int]]
    ) -> list[bytes]:
        """Crop multiple frames out of frame.

        Parameters
        ----------
        frame: bytes
            Frame to crop from.
        crop_parameters: Sequence[Tuple[int, int, int, int]]
            Parameters for each crop, specified as left position, top position,
            width, height.

        Returns
        ----------
        List[bytes]:
            Cropped frames.
        """
        try:
            # Crops may extend past the frame; that part is filled white.
            return list(
                opentile_jpeg.crop_multiple(frame, crop_parameters, background=255)
            )
        except (ValueError, opentile_jpeg.JpegError) as exception:
            raise JpegCropError(
                f"Crop of frame failed with parameters {crop_parameters}"
            ) from exception

    @classmethod
    def add_jpeg_prefix(
        cls,
        prefix: bytes,
        scan_offset: int,
        frame: Union[bytes, bytearray],
    ) -> bytes:
        """Build an interchange frame by replacing an abbreviated frame's header
        with a `prefix` produced by `calculate_prefix_and_scan_offset`.

        `prefix` and `scan_offset` are identical for every tile of a tiff page,
        so they can be computed once and reused for all tiles.
        """
        return prefix + bytes(frame[scan_offset:])

    # Adobe APP14 marker with transform flag 0= none, not encoded with Blend=1
    # (image is encoded as RGB, not YCbCr).
    _RGB_COLOR_SPACE_FIX = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00"

    @classmethod
    def calculate_prefix_and_scan_offset(
        cls,
        frame: Union[bytes, bytearray],
        jpeg_tables: bytes,
        apply_rgb_colorspace_fix: bool = False,
    ) -> tuple[bytes, int]:
        """Return the header prefix and scan data offset for an abbreviated
        frame, for use with `add_jpeg_prefix`.

        ``add_jpeg_prefix(prefix, scan_offset, frame)`` builds the interchange
        frame. The prefix and offset only depend on the frame header, which is
        identical for every tile of a tiff page, so they can be computed once and
        reused for all tiles instead of re-parsing the header for each tile.
        """
        start_of_scan_index, length = cls._find_tag(frame, cls.start_of_scan())
        if start_of_scan_index is None or length is None:
            raise JpegTagNotFound("Start of scan tag not found in header")
        scan_offset = start_of_scan_index + length + 2
        header = bytearray(frame[:scan_offset])
        if apply_rgb_colorspace_fix:
            cls._set_rgb_component_ids(header)
            tables = cls._RGB_COLOR_SPACE_FIX + jpeg_tables[2:-2]
        else:
            tables = jpeg_tables[2:-2]
        # SOI, then the tables (and APP14), then the rest of the header (start of
        # frame ... start of scan); the caller appends the scan data.
        prefix = bytes(header[:2]) + tables + bytes(header[2:])
        return prefix, scan_offset

    @classmethod
    def manipulate_header(
        cls,
        frame: bytes,
        image_size: Optional[Size] = None,
        restart_interval: Optional[int] = None,
    ) -> bytes:
        """Return frame with changed header to reflect changed image size
        or restart interval.

        Parameters
        ----------
        frame: bytes
            Frame with header to update.
        image_size: Optional[Size] = None
            Image size to update header with.
        restart_interval: Optional[int] = None
            Restart interval to update header with.

        Returns
        ----------
        bytes:
            Frame with updated header.

        """
        return bytes(
            cls._manipulate_header(bytearray(frame), image_size, restart_interval)
        )

    @classmethod
    def start_of_frame(cls) -> bytes:
        """Return bytes representing a start of frame tag."""
        return bytes([cls.TAGS["tag marker"], cls.TAGS["start of frame"]])

    @classmethod
    def start_of_scan(cls) -> bytes:
        """Return bytes representing a start of scan tag."""
        return bytes([cls.TAGS["tag marker"], cls.TAGS["start of scan"]])

    @classmethod
    def end_of_image(cls) -> bytes:
        """Return bytes representing a end of image tag."""
        return bytes([cls.TAGS["tag marker"], cls.TAGS["end of image"]])

    @classmethod
    def restart_mark(cls, index: int) -> bytes:
        """Return bytes representing a restart marker of index (0-7), without
        the prefixing tag (0xFF)."""
        return bytes([cls.TAGS["restart mark"] + index % 8])

    @classmethod
    def restart_interval(cls) -> bytes:
        return bytes([cls.TAGS["tag marker"], cls.TAGS["restart interval"]])

    @staticmethod
    def code_short(value: int) -> bytes:
        return pack(">H", value)

    MAX_SEGMENT_BYTES = 0xFFFF
    """Largest payload a segment can declare, as the segment length is a 16 bit
    value."""

    MAX_HEADER_BYTES = 2 * MAX_SEGMENT_BYTES
    """Bytes that cover a frame's header up to the start of frame tag. Enough for a
    frame carrying a maximum-size application segment (e.g. an exif thumbnail) plus
    its quantization and huffman tables. Observed ndpi frames put the tag within the
    first 626 bytes."""

    @classmethod
    def image_size(cls, frame: Union[bytes, bytearray]) -> Optional[Size]:
        """Return the image size coded in the frame's start of frame tag.

        Only the header is read, so the first `MAX_HEADER_BYTES` of the frame is
        enough.

        Parameters
        ----------
        frame: Union[bytes, bytearray]
            Frame, or the first bytes of a frame, to read the coded size from.

        Returns
        ----------
        Optional[Size]:
            The coded image size, or None if the bytes hold no complete start of
            frame tag (not a jpeg, or the header is cut short).
        """
        marker = cls.TAGS["tag marker"]
        if frame[:2] != bytes([marker, cls.TAGS["start of image"]]):
            return None
        index = 2
        while index + 4 <= len(frame):
            if frame[index] != marker:
                return None
            tag = frame[index + 1]
            if tag == cls.TAGS["start of frame"]:
                if index + 9 > len(frame):
                    return None
                height, width = unpack(">HH", frame[index + 5 : index + 9])
                return Size(width, height)
            (length,) = unpack(">H", frame[index + 2 : index + 4])
            index += 2 + length
        return None

    @staticmethod
    def _mcu_size(header: opentile_jpeg.JpegHeader) -> Size:
        """Return the MCU size in pixels: 8 pixels per luma sampling factor."""
        horizontal, vertical = header.sampling
        return Size(8 * horizontal, 8 * vertical)

    @staticmethod
    def _find_tag(
        frame: Union[bytes, bytearray], tag: bytes
    ) -> tuple[Optional[int], Optional[int]]:
        """Return first index and length of payload of tag in header.

        Parameters
        ----------
        frame: bytes
            Frame with header to search.
        tag: bytes
            Tag to search for.

        Returns
        ----------
        Tuple[Optional[int], Optional[int]]:
            Position of tag in header and length of payload.
        """
        index = frame.find(tag)
        if index != -1 and index + 4 <= len(frame):
            (length,) = unpack(">H", frame[index + 2 : index + 4])
            return index, length

        return None, None

    @classmethod
    def _manipulate_header(
        cls,
        frame: bytearray,
        size: Optional[Size] = None,
        restart_interval: Optional[int] = None,
    ) -> bytearray:
        """Return manipulated header with changed pixel size (width, height)
        and/or restart interval.

        Parameters
        ----------
        frame: bytearray
            Frame to manipulate header of.
        size: Optional[Size] = None
            Pixel size to insert into header.
        restart_interval: Optional[int] = None
            Restart interval to code into header.

        Returns
        ----------
        bytearray:
            Manipulated header.
        """
        if size is not None:
            start_of_frame_index, _ = cls._find_tag(frame, cls.start_of_frame())
            if start_of_frame_index is None:
                raise JpegTagNotFound("Start of frame tag not found in header")
            size_index = start_of_frame_index + 5
            frame[size_index : size_index + 2] = cls.code_short(size.height)
            frame[size_index + 2 : size_index + 4] = cls.code_short(size.width)

        if restart_interval is not None:
            restart_payload = cls.code_short(restart_interval)
            restart_index, _ = cls._find_tag(frame, cls.restart_interval())
            if restart_index is not None:
                # Modify existing restart tag
                payload_index = restart_index + 4
                frame[payload_index : payload_index + 2] = restart_payload
            else:
                # Make and insert new restart tag
                start_of_scan_index, _ = cls._find_tag(frame, cls.start_of_scan())
                if start_of_scan_index is None:
                    raise JpegTagNotFound("Start of scan tag not found in header")
                frame[start_of_scan_index:start_of_scan_index] = (
                    cls.restart_interval() + cls.code_short(4) + restart_payload
                )
        return frame

    @classmethod
    def _set_rgb_component_ids(cls, frame: bytearray) -> bytearray:
        """Rename the three frame components to ASCII 'R', 'G', 'B'.

        Only applied to three component (RGB) frames; other frames are returned
        unchanged. The scan component selectors reference the frame component
        ids by value and are updated to match.
        """
        start_of_frame_index, _ = cls._find_tag(frame, cls.start_of_frame())
        if start_of_frame_index is None:
            raise JpegTagNotFound("Start of frame tag not found in header")
        component_count = frame[start_of_frame_index + 9]
        if component_count != 3:
            return frame
        id_map: dict[int, int] = {}
        for component, new_id in enumerate(cls._RGB_COMPONENT_IDS):
            id_index = start_of_frame_index + 10 + component * 3
            id_map[frame[id_index]] = new_id
            frame[id_index] = new_id

        start_of_scan_index, _ = cls._find_tag(frame, cls.start_of_scan())
        if start_of_scan_index is None:
            raise JpegTagNotFound("Start of scan tag not found in header")
        scan_component_count = frame[start_of_scan_index + 4]
        for component in range(scan_component_count):
            selector_index = start_of_scan_index + 5 + component * 2
            frame[selector_index] = id_map.get(
                frame[selector_index], frame[selector_index]
            )
        return frame
