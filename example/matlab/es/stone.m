url = 'https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Stone.png';
ti = single(imread(url)) / 255;
di = nan(size(ti), 'single');
result = g2s('-a', 'es', '-ti', ti, '-di', di, '-dt', 0, ...
             '-n', 32, '-M', 8, '-R', 8, '-k', 1.5, '-s', 1927, '-j', 4);
simulation = result.simulation;
assert(isequal(size(simulation), [200 200]))
assert(all(isfinite(simulation(:))))
