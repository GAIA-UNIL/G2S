% Four white stripes, each four cells thick.
[row, ~] = ndgrid(0:31, 0:31);
ti = single(mod(floor(row / 4), 2));
di = nan(144, 144, 'single');

% The angle varies from 0 to 70 degrees, with a local tolerance of 5 degrees.
[y, x] = ndgrid(0:143, 0:143);
angle = 35 + 35 * sin(2 * pi * (x + y) / 144);
rotation = single(deg2rad(angle));
tolerance = ones(size(di), 'single') * deg2rad(5);

% For the unrotated comparison, omit the line with -rmi and -rti.
result = g2s('-a', 'ds', '-ti', ti, '-di', di, '-dt', 1, ...
             '-rmi', rotation, '-rti', tolerance, ...
             '-n', 24, '-th', 0, '-f', 0.05, '-s', 1927, '-j', 1);
simulation = result.simulation;

figure
subplot(1, 2, 1)
imagesc(ti, [0 1])
axis image off
title('Parallel lines')
subplot(1, 2, 2)
imagesc(simulation, [0 1])
axis image off
title('DS simulation')
colormap(gray)
