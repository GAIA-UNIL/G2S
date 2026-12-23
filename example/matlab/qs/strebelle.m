url = 'https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Strebelle.png';
ti = single(imread(url) >= 128);
di = nan(size(ti), 'single');
result = g2s('-a', 'qs', '-ti', ti, '-di', di, '-dt', 1, ...
             '-n', 50, '-k', 1.2, '-s', 1927, '-j', 4);
simulation = result.simulation;
assert(isequal(size(simulation), [250 250]))
assert(all(ismember(simulation(:), [0 1])))
