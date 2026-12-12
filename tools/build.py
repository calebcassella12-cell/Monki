"""Make the public web build of Monki from the project's index.html.
Usage: python3 -I tools/build.py <source index.html> <output index.html>
- adds net.js (multiplayer through public relay servers) right after the import map
- removes the private test body option (it is not ours to publish)
"""
import re, sys
src, out = sys.argv[1], sys.argv[2]
h = open(src, encoding='utf-8').read()

def sub(pat, rep, s, count=0, flags=re.S, need=True):
    n, k = re.subn(pat, rep, s, count=count, flags=flags)
    if need and k == 0:
        sys.exit('build: pattern not found: ' + pat)
    return n

# multiplayer shim: must run after the import map and before the game's module
h = sub(r'(<script type="importmap">.*?</script>)', r'\1\n<script type="module" src="net.js"></script>', h, count=1)
# private test body: drop the config entry, the credit, the toggle button and comments naming it
h = sub(r",\s*test:\{file:'test-body\.json'[^}]*\}", '', h, count=1)
h = sub(r'<p id="credit"[^>]*>.*?</p>', '<p id="credit" style="display:none"></p>', h, count=1)
h = sub(r'<button id="body"', '<button id="body" style="display:none"', h, count=1)
h = sub(r'[^\n]*(?:Gilla|axo1829|Sketchfab)[^\n]*\n', '', h, flags=0, need=False)
h = sub(r"main body \(default\) and the private[^\n]*", 'main body', h, flags=0, need=False)
# web build talks to strangers' browsers, not Claude: fix the offline message
h = h.replace('Online: not available for this viewer (sign in to Claude, and be invited)', 'Online: could not start')

for bad in ('test-body', 'Gilla', 'axo1829', 'sketchfab'):
    if bad.lower() in h.lower():
        sys.exit('build: private test body still referenced: ' + bad)
open(out, 'w', encoding='utf-8').write(h)
print('built', out, len(h), 'bytes')
