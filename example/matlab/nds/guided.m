% Two related bands in a small synthetic training image.
[x, y] = meshgrid(single(0:23), single(0:23));
guide = sin(x / 4) + cos(y / 5);
band = 0.6 * guide + 0.2 * sin(y / 2);
ti = cat(3, guide, band);

% Supply the first band everywhere and keep a few samples of the second.
di = ti;
di(:, :, 2) = nan;
di(1:6:end, 1:6:end, 2) = band(1:6:end, 1:6:end);
known = isfinite(di);
result = g2s('-a', 'nds', '-ti', ti, '-di', di, '-dt', [0 0], ...
             '-k', 8, '-nw', 0.5, '-s', 1927, '-j', 1);
simulation = result.simulation;
assert(all(isfinite(simulation(:))))
assert(all(simulation(known) == di(known)))
