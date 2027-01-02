#!/usr/bin/env bash
# Put the sample file in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/coello-dem-4000.tif" dem.tif
