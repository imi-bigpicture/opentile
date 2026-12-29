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

from datetime import datetime
from typing import Optional, cast
from unittest.mock import Mock

import pytest
from decoy import Decoy
from tifffile import TiffPage, TiffTags

from opentile.exceptions import InvalidMetadataError, MissingMetadataError
from opentile.formats.histech.histech_tiff_metadata import HistechTiffMetadata
from opentile.formats.huron.huron_tiff_metadata import HuronTiffMetadata
from opentile.formats.mikroscan.mikroscan_tiff_metadata import MikroscanTiffMetadata
from opentile.formats.motic.motic_tiff_metadata import MoticTiffMetadata
from opentile.formats.ndpi.ndpi_metadata import NdpiMetadata
from opentile.formats.philips.philips_tiff_metadata import PhilipsTiffMetadata
from opentile.formats.svs.svs_image import SvsTiledImage
from opentile.formats.svs.svs_metadata import SvsMetadata
from opentile.formats.trestle.trestle_tiff_metadata import TrestleMetadata
from opentile.formats.ventana.ventana_tiff_metadata import VentanaMetadata
from opentile.geometry import SizeMm
from opentile.metadata import SvsLikeMetadata


class TestSvsMetadata:
    @pytest.mark.parametrize(
        ["description", "expected_datetime"],
        [
            (
                "Aperio Image Library v10.0.51|Date = 12/29/09|Time = 09:59:15",
                datetime.strptime("20091229095915", "%Y%m%d%H%M%S"),
            ),
            (
                "Aperio Image Library v12.0.15|Date = 07/12/18|Time = 15:52:33|Time Zone = GMT-07:00",
                datetime.strptime("20180712155233-0700", "%Y%m%d%H%M%S%z"),
            ),
            (
                "Aperio Leica Biosystems GT450 v1.0.1|Date = 12/11/2024|Time = 12:21:45|Time Zone = GMT-0600",
                datetime.strptime("20241211122145-0600", "%Y%m%d%H%M%S%z"),
            ),
            (
                "Aperio Leica Biosystems GT450 v1.0.1|Date = 03/06/2024|Time = 12:47:56|Time Zone = GMT+429496728800",
                datetime.strptime("20240306124756", "%Y%m%d%H%M%S"),
            ),
        ],
    )
    def test_acquisition_datetime(
        self,
        decoy: Decoy,
        description: str,
        expected_datetime: Optional[datetime],
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.acquisition_datetime == expected_datetime

    @pytest.mark.parametrize(
        ["description", "manufacturer", "model", "software_versions"],
        [
            ("Aperio Image, Grundium Ocus|MPP = 0.5", "Grundium", "Ocus", None),
            ("Aperio Image, Grundium Ocus II|MPP = 0.5", "Grundium", "Ocus II", None),
            (
                "Aperio Leica Biosystems GT450 DX|ScanScope ID = 1",
                "Leica Biosystems",
                "GT450 DX",
                ["Aperio Leica Biosystems GT450 DX"],
            ),
            (
                "Aperio Image Library v12.4.7;Aperio Leica Biosystems GT450 v1.0.1|ScanScope ID = 2",
                "Leica Biosystems",
                "GT450",
                [
                    "Aperio Image Library v12.4.7",
                    "Aperio Leica Biosystems GT450 v1.0.1",
                ],
            ),
            (
                "Aperio Image Library v12.3.1",
                None,
                None,
                ["Aperio Image Library v12.3.1"],
            ),
        ],
    )
    def test_scanner_manufacturer_and_model_and_versions(
        self,
        decoy: Decoy,
        description: str,
        manufacturer: Optional[str],
        model: Optional[str],
        software_versions: Optional[list[str]],
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.scanner_manufacturer == manufacturer
        assert metadata.scanner_model == model
        assert metadata.scanner_software_versions == software_versions

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            (
                "Aperio Image|AppMag = 20|Title = univ missouri 07.15.09",
                "univ missouri 07.15.09",
            ),
            ("Aperio Image|AppMag = 20|Title = 0012345", "0012345"),
            ("Aperio Image|AppMag = 20", None),
        ],
    )
    def test_label_text(
        self, decoy: Decoy, description: str, expected: Optional[str]
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.label_text == expected

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            ("Aperio Image|AppMag = 20|ScanScope ID = SS1302", "SS1302"),
            ("Aperio Image|AppMag = 20|ScanScope ID = 0123", "0123"),
            ("Aperio Image|AppMag = 20", None),
        ],
    )
    def test_scanner_serial_number(
        self, decoy: Decoy, description: str, expected: Optional[str]
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.scanner_serial_number == expected

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            ("Aperio Image|AppMag = 20|MPP = 0.25", 0.25),
            # Hamamatsu-saved-as-Aperio uses a ',' decimal separator
            ("Aperio Image|AppMag = 20|MPP = 0,4533", 0.4533),
            # Tecmed omit the MPP key; resolution is free text in the header
            (
                "Aperio Image Library v12.3.1 \r\n149949x66142 (256x256) J2K/KDU "
                "Q=50;Scan; Scan resolution 0.274 \xb5m/Pix; Scan position X=26 mm;",
                0.274,
            ),
        ],
    )
    def test_mpp(self, decoy: Decoy, description: str, expected: float) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.mpp == expected

    def test_mpp_missing_raises(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return("Aperio Image|AppMag = 20")
        metadata = SvsMetadata(page)

        # Act, Assert
        with pytest.raises(MissingMetadataError):
            _ = metadata.mpp

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            ("Aperio Image|AppMag = 20|OffsetZ = 1.8", 1.8),
            ("Aperio Image|AppMag = 20", 0.0),
            # Leica GT450 sub-level pages have an empty description (no
            # 'Aperio ' header) — must default rather than raise.
            ("", 0.0),
        ],
    )
    def test_get_focal_plane(
        self, decoy: Decoy, description: str, expected: float
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)
        image = SvsTiledImage.__new__(SvsTiledImage)  # bypass heavy __init__
        image._page = page

        # Act
        focal_plane = image._get_focal_plane()

        # Assert
        assert focal_plane == expected

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            ("Aperio Image|AppMag = 20|Barcode = SR1274-908A", "SR1274-908A"),
            ("Aperio Image|AppMag = 20|Barcode = 12345678", "12345678"),
            ("Aperio Image|AppMag = 20|Barcode = 0012345", "0012345"),
            ("Aperio Image|AppMag = 20|Barcode = 12E45", "12E45"),
            ("Aperio Image|AppMag = 20|Barcode = ", None),
            ("Aperio Image|AppMag = 20", None),
        ],
    )
    def test_barcode(
        self, decoy: Decoy, description: str, expected: Optional[str]
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsMetadata(page)

        # Assert
        assert metadata.barcode == expected


class TestPhilipsMetadata:
    @pytest.mark.parametrize(
        ["barcode_xml", "expected"],
        [
            # Philips stores the barcode Base64-encoded; "TEFCRUwwMDAx" -> "LABEL0001".
            (
                '<Attribute Name="PIM_DP_UFS_BARCODE">TEFCRUwwMDAx</Attribute>',
                "LABEL0001",
            ),
            # Non-Base64 falls back to the raw value.
            (
                '<Attribute Name="PIM_DP_UFS_BARCODE">SR1274-908A</Attribute>',
                "SR1274-908A",
            ),
            ("", None),
        ],
    )
    def test_barcode(self, barcode_xml: str, expected: Optional[str]) -> None:
        # Arrange
        tiff_file = Mock()
        tiff_file.philips_metadata = f"<DataObject>{barcode_xml}</DataObject>"

        # Act
        metadata = PhilipsTiffMetadata(tiff_file)

        # Assert
        assert metadata.barcode == expected


class TestVentanaMetadata:
    @pytest.mark.parametrize(
        ["iscan", "expected"],
        [
            ('<iScan Barcode1D="SR1274-908A" Barcode2D="2D-VAL" />', "SR1274-908A"),
            ('<iScan Barcode2D="2D-VAL" />', "2D-VAL"),
            ('<iScan Magnification="40" />', None),
        ],
    )
    def test_barcode(self, iscan: str, expected: Optional[str]) -> None:
        # Arrange
        page = Mock()
        page.tags = {"XMP": Mock(value=iscan)}

        # Act
        metadata = VentanaMetadata(page)

        # Assert
        assert metadata.barcode == expected


class TestTrestleMetadata:
    @staticmethod
    def _page(
        description: str = "OverlapsXY= 64 64 32 32",
        resolution: Optional[tuple[int, int]] = (1, 4),
    ) -> Mock:
        page = Mock()
        page.description = description
        page.tags = (
            {}
            if resolution is None
            else {
                "XResolution": Mock(value=resolution),
                "YResolution": Mock(value=resolution),
            }
        )
        return page

    def test_mpp_and_overlap(self) -> None:
        # Arrange
        page = self._page()

        # Act
        metadata = TrestleMetadata(page)

        # Assert
        assert metadata.mpp == SizeMm(0.25, 0.25)
        assert metadata.level_overlap(1) == (32, 32)

    def test_missing_resolution_raises(self) -> None:
        # Arrange
        page = self._page(resolution=None)

        # Act, Assert
        with pytest.raises(MissingMetadataError):
            TrestleMetadata(page)

    @pytest.mark.parametrize("resolution", [(1, 0), (0, 4)])
    def test_unusable_resolution_raises(self, resolution: tuple[int, int]) -> None:
        # Arrange
        page = self._page(resolution=resolution)

        # Act, Assert
        with pytest.raises(InvalidMetadataError):
            TrestleMetadata(page)

    @pytest.mark.parametrize(
        "description", ["OverlapsXY= 64 a 32 32", "OverlapsXY= 64 -64"]
    )
    def test_unusable_overlaps_raise(self, description: str) -> None:
        # Arrange
        metadata = TrestleMetadata(self._page(description))

        # Act, Assert
        with pytest.raises(InvalidMetadataError):
            metadata.level_overlap(0)


class TestNdpiMetadata:
    @pytest.mark.parametrize(
        ["ndpi_tags", "manufacturer", "model", "software_versions"],
        [
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C10730-12",
                    "Software": "NDP.scan 3.4.1",
                },
                "Hamamatsu",
                "NanoZoomer RS (C10730-12)",
                ["NDP.scan 3.4.1"],
            ),
            (
                {"Make": "Hamamatsu", "Model": "C13210", "Software": "NDP.scan 3.3.1"},
                "Hamamatsu",
                "NanoZoomer S60 (C13210)",
                ["NDP.scan 3.3.1"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C13220",
                    "Software": "NZAcquire 3.1.10",
                },
                "Hamamatsu",
                "NanoZoomer S360 (C13220)",
                ["NZAcquire 3.1.10"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C16300-21MDEU",
                    "Software": "NZAcquireMD 1.4.50",
                },
                "Hamamatsu",
                "NanoZoomer S20MD (C16300-21MDEU)",
                ["NZAcquireMD 1.4.50"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "NanoZoomer",
                    "Software": "NDP.scan",
                },
                "Hamamatsu",
                "NanoZoomer HT (NanoZoomer)",
                ["NDP.scan"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C12000-02",
                    "Software": "NDP.scan 3.0.4",
                },
                "Hamamatsu",
                "NanoZoomer XR (C12000-02)",
                ["NDP.scan 3.0.4"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C13239-01",
                    "Software": "NDP.scan 3.4.1",
                },
                "Hamamatsu",
                "NanoZoomer S210 (C13239-01)",
                ["NDP.scan 3.4.1"],
            ),
            (
                {
                    "Make": "Hamamatsu",
                    "Model": "C9600-12",
                    "Software": "NDP.scan 2.5.89",
                },
                "Hamamatsu",
                "NanoZoomer HT (C9600-12)",
                ["NDP.scan 2.5.89"],
            ),
        ],
    )
    def test_scanner_manufacturer_and_model_and_versions(
        self,
        decoy: Decoy,
        ndpi_tags: dict[str, str],
        manufacturer: Optional[str],
        model: Optional[str],
        software_versions: Optional[list[str]],
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.ndpi_tags).then_return(ndpi_tags)

        # Act
        metadata = NdpiMetadata(page)

        # Assert
        assert metadata.scanner_manufacturer == manufacturer
        assert metadata.scanner_model == model
        assert metadata.scanner_software_versions == software_versions

    @pytest.mark.parametrize(
        ["ndpi_tags", "expected"],
        [
            ({"SlideLabel": "SR1274-908A"}, "SR1274-908A"),
            ({}, None),
        ],
    )
    def test_label_text(
        self, decoy: Decoy, ndpi_tags: dict[str, str], expected: Optional[str]
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.ndpi_tags).then_return(ndpi_tags)

        # Act
        metadata = NdpiMetadata(page)

        # Assert
        assert metadata.label_text == expected

    def test_text_tags_that_are_not_text_are_none(self, decoy: Decoy) -> None:
        # Arrange
        # tifffile returns bytes for an ascii tag that is not valid ascii.
        invalid = b"\xd9\x81\xff"
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.ndpi_tags).then_return(
            {
                "Make": invalid,
                "Model": invalid,
                "Software": invalid,
                "ScannerSerialNumber": invalid,
                "SlideLabel": invalid,
            }
        )

        # Act
        metadata = NdpiMetadata(page)

        # Assert
        assert metadata.scanner_manufacturer is None
        assert metadata.scanner_model is None
        assert metadata.scanner_software_versions is None
        assert metadata.scanner_serial_number is None
        assert metadata.label_text is None

    def test_magnification_and_offsets_that_are_not_numbers_are_none(
        self, decoy: Decoy
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.ndpi_tags).then_return(
            {
                "Magnification": b"\xd9\x81\xff",
                "XOffsetFromSlideCenter": b"\xd9\x81\xff",
                "YOffsetFromSlideCenter": "text",
                "ZOffsetFromSlideCenter": 12,
            }
        )

        # Act
        metadata = NdpiMetadata(page)

        # Assert
        assert metadata.magnification is None
        assert metadata.properties["x_offset_from_slide_center"] is None
        assert metadata.properties["y_offset_from_slide_center"] is None
        assert metadata.properties["z_offset_from_slide_center"] == 12

    def test_magnification_missing_is_none(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.ndpi_tags).then_return({})

        # Act
        metadata = NdpiMetadata(page)

        # Assert
        assert metadata.magnification is None


class TestHuronMetadata:
    @pytest.mark.parametrize(
        ["description", "expected_barcode"],
        [
            # The barcode is Base64-encoded; "MTIzNDU2Ny0x" -> "1234567-1".
            ("Resolution = 0.5 um\nBarcode = MTIzNDU2Ny0x", "1234567-1"),
            # Non-Base64 falls back to the raw value.
            ("Resolution = 0.5 um\nBarcode = not base64!", "not base64!"),
            ("Resolution = 0.5 um", None),
        ],
    )
    def test_barcode(
        self, decoy: Decoy, description: str, expected_barcode: Optional[str]
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)
        decoy.when(page.tags).then_return(cast(TiffTags, []))

        # Act
        metadata = HuronTiffMetadata(page)

        # Assert
        assert metadata.barcode == expected_barcode

    def test_mpp_and_serial(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(
            "Resolution = 0.5 um\nDeviceID = LE176"
        )
        decoy.when(page.tags).then_return(cast(TiffTags, []))

        # Act
        metadata = HuronTiffMetadata(page)

        # Assert
        assert metadata.mpp == 0.5
        assert metadata.scanner_serial_number == "LE176"


class TestSvsLikeMetadata:
    @pytest.mark.parametrize(
        "description",
        [
            "",
            "\r\n",
            "|",
            "no pipe-separated fields",
        ],
    )
    def test_description_without_fields(self, decoy: Decoy, description: str) -> None:
        """A description with nothing to parse yields empty metadata rather than
        raising, so that metadata never stops a file from being opened."""
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = SvsLikeMetadata(page)

        # Assert
        assert metadata.properties == {}
        assert metadata.magnification is None

    def test_empty_description_header(self, decoy: Decoy) -> None:
        """The header is read from the first line, which an empty description lacks.
        Asserted through Motic, which exposes it as the software version."""
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return("")

        # Act
        metadata = MoticTiffMetadata(page)

        # Assert
        assert metadata.scanner_software_versions is None


class TestMikroscanMetadata:
    def test_fields(self, decoy: Decoy) -> None:
        # Arrange: the Aperio pipe-separated layout with a Mikroscan header (synthetic
        # values; the real test file is private).
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(
            "Mikroscan Image Structure\n100x200 (256x256) JPEG / RGB Q = 30|"
            "AppMag = 40|SL5 SERIAL # = 42|Date = 01/02/03|Time = 04:05:06|"
            "MPP = 0.25"
        )

        # Act
        metadata = MikroscanTiffMetadata(page)

        # Assert
        assert metadata.mpp == 0.25
        assert metadata.magnification == 40.0
        assert metadata.scanner_manufacturer == "Mikroscan"
        assert metadata.scanner_model == "SL5"
        assert metadata.scanner_serial_number == "42"
        assert metadata.acquisition_datetime == datetime(2003, 1, 2, 4, 5, 6)

    def test_missing_serial_and_date(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return("Mikroscan Image Structure|MPP = 0.5")

        # Act
        metadata = MikroscanTiffMetadata(page)

        # Assert
        assert metadata.scanner_model is None
        assert metadata.scanner_serial_number is None
        assert metadata.acquisition_datetime is None


class TestMoticMetadata:
    def test_fields(self, decoy: Decoy) -> None:
        # Arrange: the Aperio pipe-separated layout with a Motic header (synthetic
        # values; the real test file is private).
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(
            "Motic V1.0.0\n100x200 [0,0 100x200] [512x512] JPEG/RGB Q = 75|"
            "AppMag = 40|MPP = 0.25|BackgroundColor = 16514557|Barcode = 12345"
        )

        # Act
        metadata = MoticTiffMetadata(page)

        # Assert
        assert metadata.mpp == 0.25
        assert metadata.magnification == 40.0
        assert metadata.scanner_manufacturer == "Motic"
        assert metadata.scanner_software_versions == ["V1.0.0"]
        assert metadata.barcode == "12345"

    def test_missing_barcode(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return("Motic V1.0.0|MPP = 0.5")

        # Act
        metadata = MoticTiffMetadata(page)

        # Assert
        assert metadata.barcode is None


HISTECH_DESCRIPTION = (
    "68608x95232 (256x256) JPEG/RGB Q=80|Date = 29/12/2009|Time = 12:43:52|"
    "MPP = 0.2325|3dh_PixelSizeX = 0.2325|3dh_PixelSizeY = 0.2325|"
    "3dh_Filter = Default|3dh_Profile = Current Profile"
)


class TestHistechTiffMetadata:
    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            (HISTECH_DESCRIPTION, datetime(2009, 12, 29, 12, 43, 52)),
            # Tolerate a leading blank line before the header.
            ("\r\n" + HISTECH_DESCRIPTION, datetime(2009, 12, 29, 12, 43, 52)),
            # Day first, so a day-of-month over 12 is unambiguous.
            ("header|Date = 01/02/2020|Time = 00:00:00", datetime(2020, 2, 1)),
            # Missing, incomplete and unparsable date-times.
            ("header|MPP = 0.2325", None),
            ("header|Date = 29/12/2009", None),
            ("header|Date = 2009-12-29|Time = 12:43:52", None),
        ],
    )
    def test_acquisition_datetime(
        self,
        decoy: Decoy,
        description: str,
        expected: Optional[datetime],
    ) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = HistechTiffMetadata(page)

        # Assert
        assert metadata.acquisition_datetime == expected

    def test_mpp(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(HISTECH_DESCRIPTION)

        # Act
        metadata = HistechTiffMetadata(page)

        # Assert
        assert metadata.mpp == 0.2325

    def test_properties(self, decoy: Decoy) -> None:
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(HISTECH_DESCRIPTION)

        # Act
        metadata = HistechTiffMetadata(page)

        # Assert
        assert metadata.properties == {
            "Date": "29/12/2009",
            "Time": "12:43:52",
            "MPP": "0.2325",
            "3dh_PixelSizeX": "0.2325",
            "3dh_PixelSizeY": "0.2325",
            "3dh_Filter": "Default",
            "3dh_Profile": "Current Profile",
        }

    @pytest.mark.parametrize("description", ["", "not a 3dhistech description"])
    def test_unparsable_description(self, decoy: Decoy, description: str) -> None:
        """A description that cannot be parsed must not raise, so that metadata never
        stops a file from being opened."""
        # Arrange
        page = decoy.mock(cls=TiffPage)
        decoy.when(page.description).then_return(description)

        # Act
        metadata = HistechTiffMetadata(page)

        # Assert
        assert metadata.acquisition_datetime is None
        assert metadata.properties == {}
