#!/usr/bin/env bash
# Package the standalone demo under the docs base URL. All Wasm workers must be
# below browser/ so the service worker does not need control of the whole site.
set -euo pipefail
cd "$(dirname "$0")"
source_dir=../browser/deploy
mkdir -p browser/assets
cp -R "$source_dir"/{dist,engine,source} browser/
cp "$source_dir"/assets/{Stone.png,Strebelle.png,mark.svg} browser/assets/
cp "$source_dir"/assets/{architects-daughter.woff2,architects-daughter-OFL.txt,header-bg.jpg,header-bg-CC0.txt} browser/assets/
cp "$source_dir"/*.js "$source_dir"/*.css "$source_dir"/coi-LICENSE.txt browser/
# The docs layout provides the header, navigation and footer.
awk '/<main class="standalone">/{keep=1; next} /<\/main>/{keep=0} keep' "$source_dir/index.html" > _includes/browser-demo.html
grep -q 'id="playground"' _includes/browser-demo.html
