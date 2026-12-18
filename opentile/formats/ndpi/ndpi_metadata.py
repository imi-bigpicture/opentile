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

"""Metadata parser for ndpi files."""

from datetime import datetime
from typing import Any, Optional, Union

from tifffile import TiffPage

from opentile.metadata import Metadata


class NdpiMetadata(Metadata):
    MATRIX = {
        # discontinued
        # https://www.hamamatsu.com/eu/en/support/discontinued-products.html
        "NanoZoomer HT": [
            "NanoZoomer",
            "C9600-12",
        ],
        "NanoZoomer RS": [
            "C10730-12",
        ],
        "NanoZoomer S210": [
            "C13239-01",
        ],
        "NanoZoomer XR": [
            "C12000-02",
        ],
        # current:
        # https://www.hamamatsu.com/eu/en/product/life-science-and-medical-systems/digital-slide-scanner-for-medical.html
        "NanoZoomer S20MD": [
            "C16300-11MDJ",
            "C16300-21MDEU",
            "C16300-31MDCA",
            "C16300-61MDK",
            "C16300-71MD",
        ],
        "NanoZoomer S60v2MD": [
            "C16600-21MDEU",
        ],
        "NanoZoomer S360MD": [
            "C13220-01MD",
            "C13220-11MDJ",
            "C13220-21MDEU",
            "C13220-61MDK",
            "C13220-71MD",
        ],
        "NanoZoomer S540MD": [
            "C17400-00MD",
            "C17400-21MDEU",
        ],
        "NanoZoomer S60": ["C13210", "C13210-01"],
        "NanoZoomer S360": [
            "C13220",
            "C13220-01",
            "C13220-31",
        ],
    }

    def __init__(self, page: TiffPage):
        self._tags = page.tags
        if page.ndpi_tags is not None:
            self._ndpi_tags = page.ndpi_tags
        else:
            self._ndpi_tags = {}

    @classmethod
    def get_product_name(cls, product_number: str) -> Optional[str]:
        """Return the product name for a given product number, or None if not found."""
        for name, numbers in cls.MATRIX.items():
            if product_number in numbers:
                return name
        return None

    @property
    def magnification(self) -> Optional[float]:
        magnification = self._get_optional_number("Magnification")
        if magnification is None:
            return None
        return float(magnification)

    @property
    def scanner_manufacturer(self) -> Optional[str]:
        return self._get_optional_text("Make")

    @property
    def scanner_model(self) -> Optional[str]:
        model = self._get_optional_text("Model")
        if model is None:
            return None
        product_name = self.get_product_name(model)
        if product_name:
            return f"{product_name} ({model})"
        return model

    @property
    def scanner_software_versions(self) -> Optional[list[str]]:
        software_version = self._get_optional_text("Software")
        if software_version is not None:
            return [software_version]
        return None

    @property
    def scanner_serial_number(self) -> Optional[str]:
        return self._get_optional_text("ScannerSerialNumber")

    @property
    def label_text(self) -> Optional[str]:
        return self._get_optional_text("SlideLabel")

    @property
    def acquisition_datetime(self) -> Optional[datetime]:
        datetime_tag = self._tags.get("DateTime")
        if datetime_tag is None:
            return None
        try:
            return datetime.strptime(datetime_tag.value, "%Y:%m:%d %H:%M:%S")
        except (TypeError, ValueError):
            return None

    @property
    def barcode(self) -> Optional[str]:
        return self._get_optional_text("Barcode")

    @property
    def properties(self) -> dict[str, Any]:
        properties: dict[str, Any] = {
            "x_offset_from_slide_center": self._get_optional_number(
                "XOffsetFromSlideCenter"
            ),
            "y_offset_from_slide_center": self._get_optional_number(
                "YOffsetFromSlideCenter"
            ),
            "z_offset_from_slide_center": self._get_optional_number(
                "ZOffsetFromSlideCenter"
            ),
        }
        comments = self._ndpi_tags.get("Comments")
        if isinstance(comments, str):
            properties.update(self._parse_comments(comments))
        return properties

    def _get_optional_text(self, name: str) -> Optional[str]:
        """Return the cleaned text of an ndpi tag, or None if the tag is absent, is
        not text, or is empty. A text tag with bytes that are not valid ASCII is read
        by tifffile as bytes, and is treated as absent."""
        value = self._ndpi_tags.get(name)
        if not isinstance(value, str):
            return None
        return self._clean_string(value)

    def _get_optional_number(self, name: str) -> Optional[Union[int, float]]:
        """Return the value of an ndpi tag if it is a number, otherwise None."""
        value = self._ndpi_tags.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return value

    @staticmethod
    def _parse_comments(comments: str) -> dict[str, Union[str, dict[str, str]]]:
        """Parse the NDPI ``Comments`` stream (TIFF tag 65449).

        The stream is a Hamamatsu-specific text block of ``Key=Value`` records
        terminated by ``\\r\\n`` or bare ``\\r``. Records prefixed with ``;``
        belong to a named section: a record with ``;`` and no ``=`` opens the
        section, and subsequent ``;Key=Value`` records are its entries.
        Unprefixed records are global and become top-level string values;
        sections become nested ``dict[str, str]`` values keyed by section name.
        """
        result: dict[str, Union[str, dict[str, str]]] = {}
        current: Optional[dict[str, str]] = None

        for raw_line in comments.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(";"):
                line = line[1:]
            if "=" in line:
                key, _, value = line.partition("=")
                if current is None:
                    result[key.strip()] = value.strip()
                else:
                    current[key.strip()] = value.strip()
            else:
                current = {}
                result[line.strip()] = current
        return result
