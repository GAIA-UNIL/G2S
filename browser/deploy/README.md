# G2S WebAssembly demo

This isolated demo runs Echo Sampling (ES) and QuickSampling (QS) in a browser. It opens on Stone with seed 1927. Select Strebelle for a categorical training image, switch algorithms to compare the last result from each, or run again with a new seed. Both images use the same grayscale. Timings cover simulation inside the worker.

## Hosting and testing

Serve this directory over HTTPS or loopback HTTP. A static host can supply `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` directly. Where the host omits them, the demo registers [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker/tree/7b1d2a092d0d2dd2b7270b6f12f13605de26f214) only under this folder. It waits for the worker to take control and reloads at most once. The service worker adds isolation headers to local GET responses, ignores other origins including the client bridge, and stores no application data. The MIT notice is in `coi-LICENSE.txt`. The two local changes restrict interception and resource sharing to the same origin.

Open in a fresh browser profile. Confirm that shared memory is enabled and the job finishes with multiple threads where supported. The simulation verifies each returned value against its source cell. For the initial ES examples it also compares a checksum of the source indices to a native reference. A mismatch displays a warning. A failed worker registration falls back to one thread. Use `?single=1` to exercise the single-thread build, `?algorithm=qs` for QS and `?image=strebelle` for the second grid.

### Static hosting

Copy the contents of `browser/deploy/` together. For local testing, run `python3 browser/serve.py` from the G2S repository root and visit [the standalone demo](http://localhost:8000/deploy/). The server provides isolation headers for IPv4 and IPv6 localhost. To exercise registration on a host without these headers, run `python3 -m http.server 8001 --bind 127.0.0.1 --directory browser/deploy` and open [the local static site](http://127.0.0.1:8001/).

On Cloudflare Pages, use the directory containing `index.html` as the output directory with no build command or framework preset. Keep `_headers` at its root for COOP, COEP and CORP. The simulator skips registration when the host already enables shared memory. For Cloudflare Workers Static Assets, the existing deployment command for a copy under `public/` is

```sh
npx wrangler deploy --assets ./public/ --compatibility-date 2026-07-24
```

If the deployment files are at the site root, use `--assets ./` instead. For GitHub Pages with the G2S docs, the workflow bundles the files in the browser subdirectory. The worker must stay scoped to that directory.

## Optional client connection

Opening the page starts no local polling. Select **Use from Python or MATLAB** and then **Connect** to poll the G2S client on 127.0.0.1 port 8129. Use one connected tab. A compatible released client can request QS. ES requires an experimental client with algorithm negotiation. The ES binding accepts a single 2D variable with at most 1,048,576 cells per grid. It supports the seed, threads, neighbours and scalar k, M, R and rmax options. The connection is off by default and the page includes examples for each language.

Keep `http://127.0.0.1:8129` in the page's `connect-src` policy. The examples set `-browserOrigin` to the page's exact origin. The temporary client listener closes when a command finishes. Select **Disconnect** to stop checking for new commands.

## Source and build

The [G2S sources](https://github.com/GAIA-UNIL/G2S/tree/f679a8ec079f73fac267aae911f150b4b48f1b09) are available under the GNU GPL. The QS bundles and training grids come from the upstream browser deployment. See `source/COPYING` and `source/es_bind.cpp`. With Emscripten 6.0.3 activated, run `bash source/build-es.sh /path/to/G2S` to regenerate the two ES modules from the public revision in that script. Deploy the directory as a unit so the Web Workers stay in the service worker's scope.

## Documentation theme

The Jekyll site uses the same `common.css`, `theme.js` and demo components. See `docs/sync_browser.sh` in the G2S checkout. The header uses the [Architect theme](https://github.com/pages-themes/architect/tree/v0.2.0) grid texture (CC0) and Kimberly Geswein's [Architects Daughter](https://fontsource.org/fonts/architects-daughter) (Fontsource 5.3.1, Latin regular, SIL OFL 1.1). Both files and their licenses are included in `assets/` so that the demo can load them locally.
