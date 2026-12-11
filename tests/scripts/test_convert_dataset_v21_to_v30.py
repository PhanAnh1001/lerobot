#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""v2.1 -> v3.0 conversion: info.json totals come from the converted data."""

import json

from lerobot.scripts.convert_dataset_v21_to_v30 import update_info_totals


def test_update_info_totals_uses_converted_row_count(tmp_path):
    (tmp_path / "meta").mkdir()
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": 3,
        "total_frames": 25,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": "0:3"},
        "robot_type": None,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": {"index": {"dtype": "int64", "shape": [1], "names": None}},
    }
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    episodes = [
        {"dataset_from_index": 0, "dataset_to_index": 10},
        {"dataset_from_index": 10, "dataset_to_index": 20},
    ]

    update_info_totals(tmp_path, episodes)

    written = json.loads((tmp_path / "meta/info.json").read_text())
    assert written["total_frames"] == 20
    assert written["total_episodes"] == 2
    assert written["splits"] == {"train": "0:2"}
