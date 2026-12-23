url = 'https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Stone.png';
ti = single(imread(url)) / 255;
ti(61:140, 61:140) = nan;
known = isfinite(ti);
result = g2s('-a', 'qs', '-ti', ti, '-di', ti, '-dt', 0, ...
             '-k', 1.2, '-n', 25, '-s', 1927, '-j', 4);
simulation = result.simulation;
assert(all(isfinite(simulation(:))))
assert(all(simulation(known) == ti(known)))

subplot(1, 2, 1)
imshow(ti)
title('Missing cells')
subplot(1, 2, 2)
imshow(simulation)
title('QS result')
