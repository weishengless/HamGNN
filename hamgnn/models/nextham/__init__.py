"""Experimental NextHAM representation for independent OpenMX graphs."""

from .encoder import OpenMXH0Encoder
from .representation import NextHAMRepresentation

__all__ = ["OpenMXH0Encoder", "NextHAMRepresentation"]

# Portions of transformer.py, tracegrad.py and representation.py adapt
# https://github.com/DavidYin94/NextHAM/tree/4397dc4933510d9d568f7a36f7d68e4904be0a6e
# The upstream license is kept here so it travels with the installed package.
# MIT License
#
# Copyright (c) 2026 NextHAM
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
