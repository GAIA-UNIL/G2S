#!/bin/sh
# Render a tap update from a published Git commit, leaving the recipe intact.
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <git-ref>" >&2
    exit 2
fi

cd "$(dirname "$0")"
commit=$(git rev-parse --verify --end-of-options "$1^{commit}")
url="https://github.com/GAIA-UNIL/G2S/archive/$commit.tar.gz"
mkdir -p out/Formula
tmp=$(mktemp -d out/recipe.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT

curl -fsSL "$url" -o "$tmp/source.tar.gz"
version=$(tar -xOf "$tmp/source.tar.gz" "G2S-$commit/version")
if ! printf '%s\n' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || [ "$version" != "$(git show "$commit:version")" ]; then
    echo "Invalid or mismatched version in $url" >&2
    exit 1
fi
checksum=$(shasum -a 256 "$tmp/source.tar.gz")
sha256=${checksum%% *}

sed -e "s|^  url .*|  url \"$url\"|" \
    -e "s|^  version .*|  version \"$version\"|" \
    -e "s|^  sha256 .*|  sha256 \"$sha256\"|" g2s.rb > "$tmp/g2s.rb"
mv "$tmp/g2s.rb" out/Formula/g2s.rb
echo "Wrote out/Formula/g2s.rb for G2S $version ($commit)"
