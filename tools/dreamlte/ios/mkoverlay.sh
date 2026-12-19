#!/bin/bash
# Build the iOS programs and the Metal plugin and pack them into the boot
# overlay (written to the root once launchd made it writable).
#   mkoverlay.sh OUT.ovl     (then: S8_OVERLAY=OUT.ovl make-boot.sh ...)
# S8_MESA_LIB / S8_IOS_SDK: build the plugin with its draw path (metal/build.sh);
# S8_SHADER_CACHE: the S8SC from metal/build-shaders.py, installed next to it.
# S8_ANIM: UIKit animation duration factor (0.6: 40% shorter), as a preference
# file of the user mobile (iOS has none by default).
# S8_APPS: file with one mkoverlay.py entry per line (more apps for /Applications).
# S8_APPEXPT: directory from mkappexpt.py (extension points for LaunchServices).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT
bash "$here/build.sh" "$bin"
bash "$here/../metal/build.sh" "$bin"
ext=/System/Library/Extensions/S8MaliMetal.bundle
points=()
if [ -n "${S8_APPEXPT:-}" ]; then
	for f in "$S8_APPEXPT"/*.appexpt; do
		[ -f "$f" ] || { echo "S8_APPEXPT: no .appexpt in $S8_APPEXPT" >&2; exit 1; }
		points+=("file:/System/Library/ExtensionKit/ExtensionPoints/$(basename "$f"):0644:0:0:$(realpath "$f")")
	done
fi
prefs=()
if [ -n "${S8_ANIM:-}" ]; then
	python3 -c 'import plistlib, sys; plistlib.dump({"UIAnimationDragCoefficient": float(sys.argv[1])}, open(sys.argv[2], "wb"), fmt=plistlib.FMT_BINARY)' "$S8_ANIM" "$bin/uikit.plist"
	prefs+=("file:/private/var/mobile/Library/Preferences/com.apple.UIKit.plist:0600:501:501:$bin/uikit.plist")
fi
apps=()
[ -z "${S8_APPS:-}" ] || mapfile -t apps < "$S8_APPS"
python3 "$here/../mkoverlay.py" "$out" \
	dir:/usr/appleinternal:0755:0:0 \
	dir:/usr/appleinternal/sbin:0755:0:0 \
	"file:/usr/appleinternal/sbin/launchd.s8:0755:0:0:$bin/s8gputest" \
	"dir:$ext:0755:0:0" \
	"file:$ext/Info.plist:0644:0:0:$bin/S8MaliMetal.bundle/Info.plist" \
	"file:$ext/S8MaliMetal:0755:0:0:$bin/S8MaliMetal.bundle/S8MaliMetal" \
	${S8_SHADER_CACHE:+"file:$ext/quartzcore.s8sc:0644:0:0:$(realpath "$S8_SHADER_CACHE")"} \
	${points[@]+"${points[@]}"} ${prefs[@]+"${prefs[@]}"} ${apps[@]+"${apps[@]}"}
