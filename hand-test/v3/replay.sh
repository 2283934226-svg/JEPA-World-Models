#!/bin/bash
cd "$(dirname "$0")"
exec gst-play-1.0 --no-interactive comparison.webm
