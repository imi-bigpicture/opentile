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

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from fsspec.implementations.local import LocalFileSystem

from opentile.file import OpenTileFile


@pytest.mark.unittest
class TestOpenTileFile:
    def test_close_closes_every_file_opened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        path = tmp_path / "image.tif"
        tifffile.imwrite(path, np.zeros((16, 16), np.uint8))
        opened: list[Any] = []
        open_file = LocalFileSystem.open

        def open_and_keep(*args: Any, **kwargs: Any) -> Any:
            opened.append(open_file(*args, **kwargs))
            return opened[-1]

        monkeypatch.setattr(LocalFileSystem, "open", open_and_keep)
        file = OpenTileFile(path)

        # Act
        file.close()

        # Assert
        assert opened
        assert all(handle.closed for handle in opened)
