# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``python -m nemo_speech_cpp`` runs the ``nemo-speech`` CLI."""

import sys

from .cli import main

sys.exit(main())
