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

"""Image implementation for OME tiff files."""

from typing import Optional

from tifffile import COMPRESSION, PHOTOMETRIC, TiffPage

from opentile.file import OpenTileFile
from opentile.formats.ndpi.ndpi_tiler import NdpiOneFrameImage
from opentile.geometry import Size, SizeMm
from opentile.jpeg import Jpeg
from opentile.tiff_image import AssociatedTiffImage, LevelTiffImage, ThumbnailTiffImage
from opentile.tiff_image_bases import (
    DecodedTiledTiffImage,
    NativeTiledTiffImage,
    StripedTiffImage,
)


class OmeTiffImage(StripedTiffImage):
    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_mpp: Optional[SizeMm] = None,
    ):
        super().__init__(page, file)
        self._base_mpp = base_mpp
        self._mpp = base_mpp


class OmeTiffAssociatedImage(OmeTiffImage, AssociatedTiffImage):
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._page}, {self._file}, {self._base_mpp})"

    @property
    def mpp(self) -> Optional[SizeMm]:
        return self._mpp

    @property
    def pixel_spacing(self) -> Optional[SizeMm]:
        if self.mpp is None:
            return None
        return self.mpp / 1000


class OmeTiffThumbnailImage(OmeTiffImage, ThumbnailTiffImage):
    def __init__(
        self, page: TiffPage, file: OpenTileFile, base_size: Size, base_mpp: SizeMm
    ):
        super().__init__(
            page,
            file,
        )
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
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def scale(self) -> float:
        return self._scale


class OmeTiffOneFrameImage(NdpiOneFrameImage, LevelTiffImage):
    """Some ome tiff files have levels that are not tiled, similar to ndpi.
    Not sure if this is something worth supporting yet, and if so should either
    refactor the ndpi-classes to separate out the ndpi-specific metadata
    processing or make a new metadata processing class.

    The level is a single jpeg, or jpeg strips that are concatenated into one."""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        tile_size: Size,
        base_mpp: SizeMm,
        focal_plane: float,
        optical_path: str,
    ):
        super().__init__(page, file, base_size, tile_size)
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self._scale)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)
        self._focal_plane = focal_plane
        self._optical_path = optical_path

    def _read_page_metadata(self) -> None:
        """Read nothing, as the metadata is from the OME XML and set in
        `__init__`."""

    def _read_image_size(self) -> Size:
        if len(self._page.dataoffsets) > 1:
            # The jpeg header of the first strip only holds the size of that strip.
            return Size(self._page.imagewidth, self._page.imagelength)
        return super()._read_image_size()

    def _read_whole_frame(self) -> bytes:
        return Jpeg.concatenate_scans(
            iter(self._read_frames(range(len(self._page.dataoffsets)))),
            self._page.jpegtables,
            self._page.photometric == PHOTOMETRIC.RGB,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, {self._base_size}, "
            f"{self._tile_size}, {self._base_mpp}, {self._focal_plane}, "
            f"{self._optical_path})"
        )

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pyramid_index(self) -> int:
        return self._pyramid_index

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def focal_plane(self) -> float:
        return self._focal_plane

    @property
    def optical_path(self) -> str:
        return self._optical_path


class OmeTiffStripedImage(DecodedTiledTiffImage, LevelTiffImage):
    """OME tiff level stored as strips rather than tiles (e.g. uncompressed exports).
    The page is decoded once and served as a tile grid (see `DecodedTiledTiffImage`)."""

    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        tile_size: Size,
        base_mpp: SizeMm,
        focal_plane: float,
        optical_path: str,
    ):
        """Strip-stored ome tiff level image.

        Parameters
        ----------
        page: TiffPage
            TiffPage defining the level.
        file: OpenTileFile
            File to read data from.
        base_size: Size
            Size of base level in pyramid.
        tile_size: Size
            Tile size of the grid to serve.
        base_mpp: SizeMm
            Pixel spacing of base level in pyramid.
        focal_plane: float
            Focal plane (um) of the level.
        optical_path: str
            Optical path identifier of the level.
        """
        super().__init__(page, file, tile_size=tile_size)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self._scale)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)
        self._focal_plane = focal_plane
        self._optical_path = optical_path

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, {self._base_size}, "
            f"{self._tile_size}, {self._base_mpp}, {self._focal_plane}, "
            f"{self._optical_path})"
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

    @property
    def focal_plane(self) -> float:
        return self._focal_plane

    @property
    def optical_path(self) -> str:
        return self._optical_path


class OmeTiffTiledImage(NativeTiledTiffImage, LevelTiffImage):
    def __init__(
        self,
        page: TiffPage,
        file: OpenTileFile,
        base_size: Size,
        base_mpp: SizeMm,
        focal_plane: float,
        optical_path: str,
    ):
        super().__init__(page, file)
        self._base_size = base_size
        self._base_mpp = base_mpp
        self._scale = self._calculate_scale(base_size)
        self._pyramid_index = self._calculate_pyramidal_index(self.scale)
        self._mpp = self._calculate_mpp(base_mpp, self._scale)
        self._focal_plane = focal_plane
        self._optical_path = optical_path

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self._page}, {self._file}, "
            f"{self._base_size}, {self._base_mpp}, {self._focal_plane}, "
            f"{self._optical_path})"
        )

    @property
    def mpp(self) -> SizeMm:
        return self._mpp

    @property
    def pixel_spacing(self) -> SizeMm:
        return self.mpp / 1000

    @property
    def supported_compressions(self) -> Optional[list[COMPRESSION]]:
        return None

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
    def optical_path(self) -> str:
        return self._optical_path
