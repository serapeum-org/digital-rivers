#!/usr/bin/env bash
# Put the sample files in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/coello-dem-4000.tif" .
cp "$here/../files/coello-outfall.geojson" .
