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

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tifffile
from fsspec.implementations.memory import MemoryFileSystem

from opentile.file import FsspecReader, OpenTileFile, StreamReader

CONTENT = bytes(range(256)) * 64


class ProtocolFileSystem(MemoryFileSystem):
    """Memory file system whose protocol a test sets."""


@pytest.mark.unittest
class TestFsspecReader:
    @pytest.mark.parametrize(
        ["protocol", "expected"],
        [
            ("s3", True),
            (("s3", "s3a"), True),
            (("gcs", "gs"), True),
            ("https", True),
            ("sftp", False),
            ("memory", False),
            (("abfss", "sftp"), False),
        ],
    )
    def test_supports_listed_protocols_only(
        self, protocol: str | tuple[str, ...], expected: bool
    ):
        # Arrange
        filesystem = ProtocolFileSystem(skip_instance_cache=True)
        filesystem.protocol = protocol

        # Act
        supported = FsspecReader.supports(filesystem)

        # Assert
        assert supported == expected


@pytest.mark.unittest
class TestStreamReader:
    def test_read_returns_bytes_at_offset(self):
        # Arrange
        reader = StreamReader(io.BytesIO(CONTENT))

        # Act
        data = reader.read(1000, 200)

        # Assert
        assert data == CONTENT[1000:1200]

    def test_read_multiple_returns_bytes_of_each_range(self):
        # Arrange
        reader = StreamReader(io.BytesIO(CONTENT))

        # Act
        data = reader.read_multiple([(0, 10), (500, 20)])

        # Assert
        assert data == [CONTENT[0:10], CONTENT[500:520]]

    def test_with_prefix_skips_and_prefixes_and_shares_stream(self):
        # Arrange
        stream = io.BytesIO(CONTENT)
        reader = StreamReader(stream)
        prefixed = reader.with_prefix(b"abc", 4)

        # Act
        data = prefixed.read(100, 10)
        prefixed.close()

        # Assert
        assert data == b"abc" + CONTENT[104:110]
        assert not stream.closed

    def test_close_closes_owned_stream(self):
        # Arrange
        stream = io.BytesIO(CONTENT)
        reader = StreamReader(stream)

        # Act
        reader.close()

        # Assert
        assert stream.closed

    def test_reads_from_many_threads_get_their_own_bytes(self):
        # Arrange
        reader = StreamReader(io.BytesIO(CONTENT))
        offsets = [offset for _ in range(20) for offset in range(0, 16000, 97)]

        # Act
        with ThreadPoolExecutor(16) as executor:
            data = list(executor.map(lambda offset: reader.read(offset, 100), offsets))

        # Assert
        assert data == [CONTENT[offset : offset + 100] for offset in offsets]


@pytest.mark.unittest
class TestOpenTileFileFrameReader:
    def test_file_system_not_listed_is_read_through_stream(self):
        # Arrange
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, np.zeros((16, 16), np.uint8))
        MemoryFileSystem().pipe_file("/frame_readers.tif", buffer.getvalue())

        # Act
        with OpenTileFile("memory:///frame_readers.tif") as file:
            reader = file.frame_reader

            # Assert
            assert isinstance(reader, StreamReader)
