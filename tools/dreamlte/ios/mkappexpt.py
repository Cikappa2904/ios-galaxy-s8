#!/usr/bin/env python3
"""Turn /System/Library/xpc/extensions.plist into .appexpt files.

  mkappexpt.py extensions.plist OUTDIR [KNOWN.appexpt ...]

iOS takes the extension points of its frameworks from that signed cache, and
those of /System/Library/ExtensionKit/ExtensionPoints/*.appexpt from plain
plists. On the S8 only the second kind reaches LaunchServices, so widgets and
wallpapers have no extension point. The definitions are the same dictionaries:
{identifier: definition} in an .appexpt, {identifier: {framework: definition}}
in the cache. A point that iOS already ships as an .appexpt (KNOWN) is left
out, after checking that both definitions agree.
"""
import os, plistlib, sys


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cache = plistlib.load(open(sys.argv[1], 'rb'))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    known = {}
    for f in sys.argv[3:]:
        known.update(plistlib.load(open(f, 'rb')))
    for name, d in known.items():
        if name not in cache:
            continue
        a = {k: v for k, v in d.items() if k != 'EXExtensionPointIsPublic'}
        if a not in cache[name].values():
            sys.exit(f'{name}: the cache and the .appexpt disagree')
    n = 0
    for name, frameworks in sorted(cache.items()):
        if name in known:
            continue
        if not name or '/' in name or ':' in name or name.startswith('.'):
            sys.exit(f'{name!r}: not usable as a file name')
        # iOS takes the first usable framework of an entry (translateXPCCacheDictionary:)
        d = next((v for v in frameworks.values() if isinstance(v, dict) and v), None)
        if d is None:
            sys.exit(f'{name}: no definition')
        with open(os.path.join(out, name + '.appexpt'), 'wb') as f:
            plistlib.dump({name: d}, f)
        n += 1
    print(f'{n} extension points written, {len(known)} already shipped by iOS')


if __name__ == '__main__':
    main()
