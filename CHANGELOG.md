# opentile changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.28.0] - 2026-12-02

### Added

- `JpegInfo.photometric_interpretation`, the DICOM photometric interpretation of a JPEG frame: `MONOCHROME2` for one component, `RGB` if the frame signals RGB, and otherwise `YBR_FULL_422`, whatever the subsampling.

### Changed

- Frames of files on remote file systems other than s3, gcs, abfs and http are read through a stream of the file, instead of by opening the file for each frame. Local files are read as before.
- Overview and thumbnail images of other compressions than JPEG, LZW or uncompressed are served instead of raising `NonSupportedCompressionError`.
- Label, overview and thumbnail images with a different bit depth per sample (e.g. RGB565) raise `UnsupportedFileError`.
- `JpegCropError` is an `OpenTileError` and a `ValueError`. A failed crop of a re-tiled level raises it instead of a plain `ValueError`.
- The error raised for a JPEG that lacks an expected marker is an `OpenTileError`.

### Fixed

- Strip-stored OME-TIFF levels with a compression other than JPEG (e.g. LZW or DEFLATE) reported that compression although `get_tile()` serves raw pixels. They now report `COMPRESSION.NONE`.
- `get_tile()` returned only the first strip of svs and Motic labels, and only the first strip or tile of OME-TIFF label, macro and thumbnail images stored as several. It now returns the whole image as one tile: JPEG strips are joined losslessly, and other images are returned as raw pixels, reported as `COMPRESSION.NONE`.
- Associated images stored as several LZW strips (e.g. the Motic macro) were returned as joined strips, of which only the first could be decoded. They are now returned as raw pixels, reported as `COMPRESSION.NONE`.
- Decoded tiles of images storing each sample in a separate plane (e.g. strip-stored planar OME-TIFF levels) held the wrong pixels. The samples are now the last axis.
- Tiled OME-TIFF levels storing each color in a separate plane served the tiles of the first color only. Getting such a level now raises `UnsupportedFileError`.
- Only the first strip of OME-TIFF levels stored as several JPEG strips was read. The strips are now joined losslessly and served as JPEG tiles, or, for levels storing each sample in a separate plane, decoded and served as raw pixels, reported as `COMPRESSION.NONE`. Levels served as JPEG tiles still can not be read if, padded to whole tiles, they exceed 65,500 pixels on a side or about 179 million pixels.
- OME-TIFF levels stored as a single JPEG with separate JPEG tables could not be read.
- Untiled JPEG OME-TIFF levels raised `ValueError` unless the resolution tags of the file were in centimeters, although the pixel size is read from the OME metadata.
- `get_all_tiles(raw=True)` returned data that did not match the tiles for images that are not natively tiled, such as cropped Argos and Ndpi labels, re-tiled Ndpi levels (raising `IndexError` for single-frame ones) and decoded images, and tiles from the wrong position for Leica SCN labels. `raw` is now ignored for images that are not natively tiled.
- Closing a tiler left a handle to the file open, so that on Windows the file could not be deleted.
- Uncompressed images with big-endian pixels of 16 bits or wider, and bit-packed label, overview and thumbnail images, were returned as stored in the file. They are now returned as pixels in native byte order. Such tiled images offer no `tile_byte_ranges`, and `get_all_tiles(raw=True)` still returns their stored tiles.
- Overview and thumbnail images stored as a single JPEG strip with restart markers were returned corrupted. A single strip is no longer rewritten, only given the JPEG tables of the file if it uses them.
- OME-TIFF label, macro and thumbnail images and svs and Motic labels stored as a single JPEG with separate JPEG tables were returned without the tables. They are now returned as a complete JPEG.
- Images stored as several JPEG strips with huffman tables of their own, such as the coarsest level of some QPTIFF files, or with restart markers, were returned corrupted. They are now joined correctly, and strips that can not be joined without loss raise `JpegConcatenateError`, an `OpenTileError`.

## [0.27.0] - 2026-11-19

### Added

- `TiffImage.tile_byte_ranges`, the position and length in the file of each tile, and `TiffImage.frame_reader`, to read a tile directly from the file as `get_tile()` serves it. None where tiles are assembled (ndpi jpeg levels).
- `Settings.max_file_handles_per_file` (default 8), the most handles open to a local file at once. A read beyond waits for a handle.
- `MissingMetadataError`, an `OpenTileError` and a `ValueError`, raised when a file lacks metadata opentile needs to read it: the pixel size of an OME-TIFF, Philips, QPTIFF or SVS file, and the scan resolution, scanned areas or iScan element of a Ventana file. These were plain `ValueError`s.
- `InvalidMetadataError`, an `OpenTileError` and a `ValueError`, raised when a file has metadata opentile needs to read it, but with values that are unlikely to be valid for the format.
- `UnsupportedMetadataError`, an `OpenTileError` and a `ValueError`, raised when a file has metadata with values that may be valid for the format but that opentile does not handle.
- `LevelTiffImage.origin_offset`: the position of a level's first pixel on the base level, in base-level pixels. Zero for levels covering the whole base level. Trestle levels cropped by the base level's overlap report it. A shortfall that is only size rounding (an odd base size) gives no offset.

### Changed

- Trestle levels are served re-gridded into non-overlapping `tile_size` tiles when that is lossless (baseline 8-bit JPEG, with the tile step and `tile_size` multiples of the JPEG MCU), by copying JPEG blocks. Their `image_size` is then the de-overlapped size and `overlap` is None. Levels without overlap at the stored tile size are served as stored, also without `overlap`. Other levels are served as stored with an `overlap` placement, as before.
- Lossless JPEG cropping and blank tiles use the new `opentile-jpeg` package (in this repository) instead of PyTurboJPEG. libjpeg-turbo is included in its wheels, so it no longer has to be installed separately.
- `get_tile()` and `get_tiles()` read a tile with a single read at its byte range, with the jpeg tables of the page put in place of the abbreviated header, instead of reading the frame and then adding the tables.
- `OpenTile.open()` raises `UnsupportedFileError` when no tiler supports the file, and for an OME-TIFF whose physical size is not in micrometers. These were plain `NotImplementedError`s; `UnsupportedFileError` is one, so code catching `NotImplementedError` is unaffected. A file opentile does not read now raises an `OpenTileError`, so a caller trying several readers can tell it from other errors.
- A Trestle file without its pixel size raises `MissingMetadataError` instead of `KeyError`, and one with a pixel size or `OverlapsXY` that is not valid raises `InvalidMetadataError` instead of `ZeroDivisionError` or `ValueError`. Requesting a Trestle label, overview or thumbnail, which Trestle stores in separate files, raises `MissingAssociatedImageError` instead of `NotImplementedError`.
- Ventana base-level tiles are placed from each measured joint between neighbours, including the shift across it, instead of from mean overlaps per row and column, so tiles line up more accurately. Tile positions are whole pixels, and the composed level sizes change slightly.
- Opening a Ventana bif file whose stitching metadata is incomplete raises `MissingMetadataError`, one whose stitching metadata is not valid `InvalidMetadataError`, and one with a layout opentile does not place (an area origin off the tile grid, or scanned areas that overlap) `UnsupportedMetadataError`, instead of guessing the tile layout. A Ventana XMP that is not well-formed raises `InvalidMetadataError`.
- Reduced Ventana levels cut each downsampled tile share at its exact (possibly fractional) boundaries, and round the composed size up instead of to nearest, so the last share is never cut off.

### Removed

- The `turbo_path` parameter of `OpenTile.open()`, the tilers and `Jpeg`.
- `opentile.jpeg.jpeg.find_turbojpeg_path()` and `Jpeg.subsample_to_mcu()`.
- The `jpeg` parameter of the image classes. `Jpeg` holds no state, so its methods are now class methods.

### Fixed

- Reading tiles from a network drive could return a truncated tile.

## [0.26.0] - 2026-09-28

### Changed

- `get_tile()` and `get_tiles()` raise `ValueError` for a position outside the tiled size. They used to serve another tile's data, as a position past the last column maps to the same frame index as the first column of the next row and a negative position indexes backwards from the last frame.
- `NdpiMetadata.scanner_model` returns the Hamamatsu product name (e.g. `NanoZoomer S360MD`) for a known product number in the Model tag (e.g. `C13220-21MDEU`), rather than the number itself. Unknown numbers are returned as before.

### Fixed

- Sparse tiles in Philips and Argos levels could be served as corrupt jpeg data when both sparse and populated tiles were read from the same level.
- `get_tiles()` served empty frames, or raised `IndexError`, for sparse tiles in Philips and Argos levels, where `get_tile()` correctly served a blank tile.
- Creating a blank tile looped forever on a jpeg whose quantisation table declares a length below the two byte minimum, and raised `struct.error` on a truncated one. Both are now reported as a missing quantisation table.
- The file was left open when `OpenTile.open()` found no supported tiler, or when the tiler failed to construct.

## [0.25.0] - 2026-08-17

### Added

- `Tiler.pyramids` returning the file's pyramidal images as `Pyramid` objects (name, level images, base size, base mpp, and an optional slide `position`). `levels` is the primary pyramid's levels (`pyramids[0]`) and is unchanged for single-pyramid files. Formats with several scanned regions expose one readable `Pyramid` per region, each with its own base size, mpp and position.
- `Settings` (immutable) and `get_settings`, `set_default_settings` and `use_settings` for configuring opentile.
- `Metadata.barcode` property returning the slide barcode value if present in the file.
- Scanner manufacturer and model for Grundium Ocus svs files, which use an `Aperio Image, Grundium` description header: the manufacturer is reported as `Grundium` and the model is read from the header.
- Support for strip-stored (e.g. uncompressed) OME-TIFF levels, decoded once and served as a tile grid.
- OME-TIFF levels now report the per-page focal plane (Z dimension) and optical path (C dimension), so multi-plane z-stacks are surfaced as separate focal planes instead of being flattened.
- Ventana bif files now expose their `Overview` series as an overview associated image, instead of never serving one.
- Support for reading NDPI levels compressed with JPEG XR (`JPEGXR_NDPI`), exposed as native tiles with a zero-overlap `TileOverlap` for the consumer to stitch.
- Support for reading Huron (MACROscan) tiff files, detected by an `Image Dimensions =` field in the description. Natively tiled JPEG 2000 or jpeg levels.
- Support for reading Mikroscan (SL5) tiff files, detected by a `Mikroscan Image Structure` header. Natively tiled jpeg levels.
- Support for reading Motic tiff files, detected by a `Motic <version>` header on an Aperio-like description. Natively tiled jpeg levels.
- Support for reading PerkinElmer/Akoya qptiff (`.qptiff`), detected by a `Software` tag starting with `PerkinElmer-QPI`. Brightfield and fluorescence, the latter exposing each band as an `optical_path`.
- Support for reading Leica SCN (`.scn`), detected by the Leica SCN XML in the first page's `ImageDescription`. Each non-macro ROI is exposed as its own pyramid via `pyramids` (the largest as `levels`), the macro as the overview and a label cropped from it. Z-stacks and multi-channel (fluorescence) files are not supported.
- Support for reading Argos (`.avs`), detected by TIFF tag 65000 holding `Argos.Scan.Metadata` XML. Sparse tiles are served as blank jpeg tile. Z-stack focal planes exposed via `focal_plane`.
- Metadata for 3DHistech tiff files, parsed from the Aperio-like description: acquisition datetime (day-first `Date` and `Time` fields) and the remaining fields as `properties`.
- `opentile.exceptions` module with a common `OpenTileError` base (so callers can catch every opentile error with one `except`) and `UnsupportedFileError`, `NonSupportedCompressionError`, `NonDyadicPyramidLevelError`, and `MissingAssociatedImageError`.

### Fixed

- Non-tiled NDPI levels now take their size from the level's jpeg rather than the tiff tags. On heavily downsampled levels the two disagree: the tags round only the dimension that is fractional, while the jpeg adjusts both to preserve the aspect ratio (e.g. tags 322x167 for a jpeg of 322x166).
- `get_all_tiles()` and `get_all_tiles_decoded()` returned the wrong set of tiles for levels served on a different tile grid than the stored one (NDPI, and strip-stored OME levels). The iterated region was built from the stored tile size before the requested tile size was applied, so an NDPI level of 800x596 served as 512x512 tiles yielded one tile instead of four.
- Parsing of MPP and focal plane for some Aperio SVS files: tolerate a `,` decimal separator and a missing `MPP` key (falling back to the `Scan resolution` header field), and handle sub-level pages with an empty image description (e.g. Leica GT450).
- Opening older-schema (OME-2015) OME-TIFF files raised `ImportError` because `lxml` was not installed; `lxml` is now a dependency.
- Ventana `DOWN` tile joint directions are now read as row overlaps, matching the existing handling of `LEFT` as a column overlap. `Direction` names the axis the overlap was measured along rather than the tile relation, so `DOWN` is equivalent to `UP` just as `LEFT` is to `RIGHT`.
- Parsing an empty image description with the Aperio-like parser raised `IndexError` instead of yielding empty metadata.

### Changed

- Minimum supported Python and dependency versions now follow [SPEC 0](https://scientific-python.org/specs/spec-0000/).
- Minimum `tifffile` is now `2026.6.1`, which fixes reading short ASCII string tag values from NDPI (Hamamatsu stores all ASCII values out-of-line, so `label_text`/`barcode` values of <=4 bytes were misread by older versions; e.g. a `SlideLabel` of `A1` read as `K`).

### Removed

- The mutable `settings` global (`settings.<field> = ...`). Change the process-wide default with `set_default_settings(Settings(...))` instead.
- Support for Python 3.9, 3.10, and 3.11 (following SPEC 0; numpy and tifffile are already Python >=3.12 only). The minimum is now Python 3.12.

## [0.24.0] - 2026-07-10

### Added

- Support for reading Trestle (`.tif`, `Software` starting with `MedScan`) and Ventana (`.bif`, including multi-area slides) whole-slide images, whose tiles overlap their neighbours. `OverlappingLevelTiffImage` serves the raw overlapping tiles by grid position and additionally exposes `TiffImage.overlap` (a `TileOverlap` giving the de-overlapped level size and each source tile's position), so a consumer can compose non-overlapping output tiles.
- Support for already-stitched (non-overlapping) Ventana tiff files, whose level page carries no `EncodeInfo`/XMP: they are served as a plain tiled pyramid (`VentanaLevelTiffImage`) with the iScan metadata read from the associated page that carries it. Raw (overlapping) `.bif` files are unaffected.
- `Metadata.label_text` property returning the slide label/barcode text if present in the file (svs `Title`, ndpi tag 65427 `SlideLabel`), `None` otherwise.
- `TiffImage.encoded_info` property returning the parsed properties of the encoded image data: a `JpegInfo` (coding process, bit depth, components, subsampling, RGB signal, lossless predictor) for JPEG, a `Jpeg2000Info` (reversible wavelet, multiple component transform, components, subsampling, bit depth, extended capabilities) for JPEG 2000, or `None` for other compressions. Read from the codestream markers, without decoding pixels.
- `SvsMetadata` now derives scanner fields from the Aperio SVS header — `scanner_manufacturer`, `scanner_model`, and `scanner_software_versions`.

### Changed

- `Tiler.levels` now drops trailing coarse levels whose downsample is not a clean power of two instead of raising when building the level list, so such files open (their usable dyadic levels are still served).
- Corrected the misspelled `Metadata` acquisition datetime property, now `acquisition_datetime` (all formats).
- `TiffImage.photometric_interpretation` and `TiffImage.subsampling` are now derived from the codestream (`encoded_info`) rather than the sometimes-mislabelled TIFF tags, falling back to the tag only when the codestream carries no colorspace signal.
- The default optical path identifier is now `1` instead of `0`.
- svs `acquisition_datetime` now applies the file's `Time Zone` field (`GMT±HH:MM`) when present, returning a timezone-aware datetime instead of a naive one, and parses both `MM/DD/YYYY` and `MM/DD/YY` date formats.

### Fixed

- The svs RGB colorspace fix (which signals RGB on Aperio's marker-less RGB JPEG) is now only applied to JPEG pages whose photometric interpretation is RGB, instead of unconditionally for all JPEG compressed svs pages.
- ndpi `Tiler.labels` is now populated (from the label cropped out of the macro/overview series), instead of always being empty, so consumers see the label image.

## [0.23.0] - 2026-06-24

### Added

- `SvsMetadata.properties` now exposes the parsed Aperio `ImageDescription` fields (AppMag, MPP, scan date/time, dimensions, etc.) instead of returning an empty dict.
- Support for reading LZW-compressed striped svs images (e.g. an LZW-compressed overview).

### Changed

- Reconstructed jpeg frames now place the quantization tables before the start of frame marker, so the tables precede the frame that references them (matching the order produced by libjpeg).
- For svs, the components of reconstructed jpeg frames are renamed to ASCII `R`, `G`, `B` as a marker-independent RGB signal alongside the Adobe APP14 marker, so the stream is still recognised as RGB if the APP14 marker is stripped.

## [0.22.0] - 2026-06-17

### Added

- `NdpiMetadata.properties` now exposes the parsed contents of the NDPI `Comments` tag (TIFF 65449). Global `Key=Value` records are hoisted to top-level string entries and named sections (e.g. `NDP Shading Data`) become nested `dict[str, str]` values keyed by section name.
- Support for reading uncompressed striped svs images (e.g. an uncompressed thumbnail or overview).

### Changed

- `Tiler.levels`, `.labels`, `.overviews`, and `.thumbnails` are now cached, so repeated access (e.g. once per tile read) no longer rebuilds the list each time. The per-image `TiffImage`s were already cached, but the surrounding list was reconstructed on every access.
- `OpenTileFile` now serves frame reads through a positioned reader so concurrent tile reads no longer serialize on a shared file-handle lock: local files use a pool of raw file handles, with contiguous reads coalesced into a single read; remote files use the fsspec filesystem's ranged reads (`cat_file`/`cat_ranges`, fetched concurrently for a batch).
- Replaced `black` and `flake8` with `ruff` (lint + format) and added `pyright` for type checking, matching the dev tooling used in `wsidicom`. CI lint workflow updated accordingly and type hints modernized to PEP 585 builtins / `collections.abc` imports.
- `NdpiTiler.supported()` now returns `False` for NDPI files whose level, overview, or label pages are not JPEG (e.g. JPEG XR fluorescence slides), and `PhilipsTiffTiler.supported()` now returns `False` for Philips files whose level pages are not JPEG. Previously these files were detected as supported and then raised `NotImplementedError` during image construction.

### Fixed

- `NdpiMetadata.properties["z_offset_from_slide_center"]` is now populated from the `ZOffsetFromSlideCenter` NDPI tag. Previously a typo (`ZXOffsetFromSlideCenter`) caused it to always be `None`.
- `SvsTiledImage.photometric_interpretation` now reports `YCBCR` for Aperio JPEG 2000 levels (compression `APERIO_JP2000_YCBC` / 33003 and `APERIO_JP2000_RGB` / 33005), which store YBR components but mislabel the TIFF Photometric tag as `RGB`.
- Chroma subsampling of the RGB channels when re-encoding scaled or edge-repaired tiles of RGB svs levels. Aperio tags full-resolution RGB JPEG with a bogus `YCbCrSubSampling` of `(2, 2)`, which was passed to the encoder; `SvsTiledImage.subsampling` now reports `(1, 1)` for RGB so re-encoded tiles stay 4:4:4.

## [0.21.0] - 2026-05-21

### Added

- Compatibility with PyTurboJPEG 2.x.
- `TiffFormat` enum and `format` property on tilers identifying the tiff format. `OpenTile.detect_format()` now returns a `TiffFormat` instead of a string.

### Changed

- Relaxed upper version bounds for Pillow, defusedxml, ome-types, fsspec, universal-pathlib, and dev dependencies.

### Fixed

- Memory leak from `lru_cache` on tiler and image methods keeping every opened file alive for the lifetime of the process; method caches are now per-instance and released when the tiler is closed.
- Corrupt jpeg produced by `Jpeg.concatenate_scans()` for striped svs images (thumbnail and overview) when the scan width or height is not a multiple of the mcu size.

## [0.20.0] - 2025-12-09

### Changed

- Changed from poetry to uv.

### Fixed

- Search for both `libturbojpeg.dll` and `turbojpeg.dll` when initiating TurboJpeg on Windows.

## [0.19.0] - 2025-09-29

### Changed

- Relax compression restriction for svs images.

### Fixed

- Squeeze returned data from `get_decoded_tile()`.
- Use correct bit deepth and fill color for out-of-bounds tiles.

## [0.18.0] - 2025-05-15

### Added

- Support for multiple focal planes for svs files.

## [0.17.0] - 2025-04-25

### Changed

- Overview images from ndpi files covers whole slide.

### Removed

- Image offset from (svs) metadata.

## [0.16.0] - 2025-03-29

### Added

- Abstract classes `LevelTiffImage`, `ThumbnailTiffImage`, and `AssociatedTiffImage` to annotate the types of images returned by tiler.
- Tolerance check for calculating pyramid index.

### Changed

- Changed several properties to private.

## [0.15.1] - 2025-03-13

### Fixed

- Incorrect pixel spacing parsing for philips and histech tilers.

## [0.15.0] - 2025-01-30

### Added

- Reading out thumbnails from supported formats.

## [0.14.0] - 2025-01-29

### Added

- Property `compressed_size` returning the size of all frames, with jpeg headers if separated.

## [0.13.4] - 2024-11-06

### Fixed

- Added `APERIO_JP2000_YCBC` as supported compression format for svs files.

## [0.13.3] - 2024-10-10

### Fixed

- Relaxed numpy requirement.

## [0.13.2] - 2024-09-06

### Fixed

- Rounding error when calculating level pyramid index if downsampled image size was rounded up.

## [0.13.1] - 2024-07-01

### Fixed

- Fix for not closing file handle when `OpenTile.open()` is not used as a context manager.

## [0.13.0] - 2024-07-01

### Changed

- More efficient `OpenTile.open()` by reusing the `TiffFile` instance.

### Removed

- `OpenTile.get_tiler()` method removed. Use `OpenTile.detect_format()` to get the format of a file or `OpenTile.open()` to get an opened instance of a tiler instead.

### Fixed

- Missing to close file handle when using `OpenTile.open()` or `OpenTile.detect_format()`.

## [0.12.0] - 2024-02-20

### Added

- Support for opening files using fsspec.

## [0.11.2] - 2024-02-20

### Fixed

- Updated `ome-types` to 0.5.0.

## [0.11.1] - 2023-12-06

### Fixed

- Missing jpeg headers when using TurboJpeg 3.
- Check for either `libturbojpeg.dll` or `turbojpeg.dll`.

## [0.11.0] - 2023-12-06

### Changed

- Return iterators of tiles instead of lists.
- Encode Jpeg and Jpeg 2000 using imagecodecs.

## [0.10.4] - 2023-11-30

### Fixed

- Order of pixel spacing for philips tiff files.

## [0.10.3] - 2023-09-01

### Fixed

- Change version requirement for tifffile and imagecodecs to allow newer versions.

## [0.10.2] - 2023-08-29

### Fixed

- Bumped version of ome-types to support pydantic 2.0.

## [0.10.1] - 2023-07-07

### Fixed

- Bumped version of ome-types to pin pydantic to 1.x.

## [0.10.0] - 2023-06-26

### Changed

- Relaxed python requirement to >= 3.8.

## [0.9.0] - 2023-04-03

### Added

- Basic support for OME tiff files.

### Changed

- Refactored code, renamed OpenTilePage to TiffImage (and reflecting the change to subclasses). Removed abstract method get_image() and added abstract methods get_level(), get_label(), and get_overview().

## [0.8.1] - 2023-03-31

### Added

- Added conda installation instructions to readme.

### Changed

- Implementation and use of Region updated to that of wsidicom.

## [0.8.0] - 2023-03-21

### Added

- Added optional image_offset property in metadata class.

### Fixed

- Fixed error in readme.

## [0.7.1] - 2023-03-15

### Fixed

- Use MCU read from frame instead of from subsampling tag as the latter can be incorrect.

## [0.7.0] - 2023-02-13

### Changed

- Crop out label and overview page from macro page of ndpi-files.

## [0.6.0] - 2023-01-24

### Changed

- Added Python 3.11 as supported version.

## [0.5.0] - 2022-12-13

### Changed

- get_tiles() changed from list comprehension of get_tile to sequentially read all tiles and then process them. This allows all tiles to be read with the same file lock improving threading performance.

## [0.4.2] - 2022-11-24

### Fixed

- Use PHOTOMETRIC-enum from tifffile for photometric interpretation.
- Update imagecodecs to 2022.9.26.

## [0.4.1] - 2022-11-24

### Fixed

- Added missing tag in Philips tiff tiler.

## [0.4.0] - 2022-11-24

### Added

- Support for 3DHISTECH tiff files.
- Tiler-property `icc_profile` returning icc profile if found in file.

### Changed

- tifffile minimum version set to 2022.5.4.
- Replaced Dict property `properties` of tilers with property `metadata` of Metadata-class.

### Fixed

- Use `COMPRESSION`-enum from TiffFile for compression type checks.
- Decompress jpeg data to RGB instead of BGR when using turbojpeg.

## [0.3.0] - 2022-04-20

### Added

- Scripts and github actions for downloading test data.
- Properties photometric_interpretation, subsampling, and samples_per_pixel for OpenTilePage.
- __enter__ and __exit__ for Tiler.
- __version__ added.

### Changed

- Dropped support for python 3.7.

### Fixed

- Generation of blank tiles for philips tiff.
- Border appearing when cropping one-frammed ndpi pages.
- Even more descriptive error when jpeg crop fails.

## [0.2.0] - 2022-02-14

### Added

- Support for svs overview and label images.

### Changed

- More descriptive error when jpeg crop fails.

### Fixed

- Jpeg tables are not duplicated.
- Return j2k and not jp2 when encoding jpeg2000.

## [0.1.1] - 2021-12-02

### Changed

- Fix calculations of pixel spacing and mpp.

## [0.1.0] - 2021-11-30

### Added

- Initial release of opentile.

[Unreleased]: https://github.com/imi-bigpicture/opentile/compare/v0.28.0..HEAD
[0.28.0]: https://github.com/imi-bigpicture/opentile/compare/v0.27.0..v0.28.0
[0.27.0]: https://github.com/imi-bigpicture/opentile/compare/v0.26.0..v0.27.0
[0.26.0]: https://github.com/imi-bigpicture/opentile/compare/v0.25.0..v0.26.0
[0.25.0]: https://github.com/imi-bigpicture/opentile/compare/v0.24.0..v0.25.0
[0.24.0]: https://github.com/imi-bigpicture/opentile/compare/v0.23.0..v0.24.0
[0.23.0]: https://github.com/imi-bigpicture/opentile/compare/v0.22.0..v0.23.0
[0.22.0]: https://github.com/imi-bigpicture/opentile/compare/v0.21.0..v0.22.0
[0.21.0]: https://github.com/imi-bigpicture/opentile/compare/v0.20.0..v0.21.0
[0.20.0]: https://github.com/imi-bigpicture/opentile/compare/v0.19.0..v0.20.0
[0.19.0]: https://github.com/imi-bigpicture/opentile/compare/v0.18.0..v0.19.0
[0.18.0]: https://github.com/imi-bigpicture/opentile/compare/v0.17.0..v0.18.0
[0.17.0]: https://github.com/imi-bigpicture/opentile/compare/v0.16.0..v0.17.0
[0.16.0]: https://github.com/imi-bigpicture/opentile/compare/v0.15.1..v0.16.0
[0.15.1]: https://github.com/imi-bigpicture/opentile/compare/v0.15.0..v0.15.1
[0.15.0]: https://github.com/imi-bigpicture/opentile/compare/v0.14.0..v0.15.0
[0.14.0]: https://github.com/imi-bigpicture/opentile/compare/v0.13.3..v0.14.0
[0.13.4]: https://github.com/imi-bigpicture/opentile/compare/v0.13.2..v0.13.3
[0.13.3]: https://github.com/imi-bigpicture/opentile/compare/v0.13.2..v0.13.3
[0.13.2]: https://github.com/imi-bigpicture/opentile/compare/v0.13.1..v0.13.2
[0.13.1]: https://github.com/imi-bigpicture/opentile/compare/v0.13.0..v0.13.1
[0.13.0]: https://github.com/imi-bigpicture/opentile/compare/v0.12.0..v0.13.0
[0.12.0]: https://github.com/imi-bigpicture/opentile/compare/v0.11.2..v0.12.0
[0.11.2]: https://github.com/imi-bigpicture/opentile/compare/v0.11.1..v0.11.2
[0.11.1]: https://github.com/imi-bigpicture/opentile/compare/v0.11.0..v0.11.1
[0.11.0]: https://github.com/imi-bigpicture/opentile/compare/v0.10.4..v0.11.0
[0.10.4]: https://github.com/imi-bigpicture/opentile/compare/v0.10.3..v0.10.4
[0.10.3]: https://github.com/imi-bigpicture/opentile/compare/v0.10.2..v0.10.3
[0.10.2]: https://github.com/imi-bigpicture/opentile/compare/v0.10.1..v0.10.2
[0.10.1]: https://github.com/imi-bigpicture/opentile/compare/v0.10.0..v0.10.1
[0.10.0]: https://github.com/imi-bigpicture/opentile/compare/v0.9.0..v0.10.0
[0.9.0]: https://github.com/imi-bigpicture/opentile/compare/v0.8.1..v0.9.0
[0.8.1]: https://github.com/imi-bigpicture/opentile/compare/v0.8.0..v0.8.1
[0.8.0]: https://github.com/imi-bigpicture/opentile/compare/v0.7.1..v0.8.0
[0.7.1]: https://github.com/imi-bigpicture/opentile/compare/v0.7.0..v0.7.1
[0.7.0]: https://github.com/imi-bigpicture/opentile/compare/v0.6.0..v0.7.0
[0.6.0]: https://github.com/imi-bigpicture/opentile/compare/v0.5.0..v0.6.0
[0.5.0]: https://github.com/imi-bigpicture/opentile/compare/v0.4.2..v0.5.0
[0.4.2]: https://github.com/imi-bigpicture/opentile/compare/v0.4.1..v0.4.2
[0.4.1]: https://github.com/imi-bigpicture/opentile/compare/v0.4.0..v0.4.1
[0.4.0]: https://github.com/imi-bigpicture/opentile/compare/v0.3.0..v0.4.0
[0.3.0]: https://github.com/imi-bigpicture/opentile/compare/v0.2.0..v0.3.0
[0.2.0]: https://github.com/imi-bigpicture/opentile/compare/v0.1.1..v0.2.0
[0.1.1]: https://github.com/imi-bigpicture/opentile/compare/v0.1.0..v0.1.1
[0.1.0]: https://github.com/imi-bigpicture/opentile/tree/v0.1.0
