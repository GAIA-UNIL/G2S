% Grids use (z, y, x). Only the left face of the simulation is known.
ti = zeros(40, 16, 24, 'single');
ti(9:12, :, :) = 1;
ti(29:32, :, :) = 1;
di = nan(40, 16, 64, 'single');
di(:, :, 1) = ti(:, :, 1);

% Vary dip along x. Rotate about y with quaternion (0, sin(a/2), 0, cos(a/2)).
[~, ~, x] = ndgrid(0:39, 0:15, 0:63);
dip = deg2rad(35) .* cos(3 * pi .* x ./ size(di, 3));
rotation = zeros([size(di), 4], 'single');
rotation(:, :, :, 2) = sin(dip ./ 2);
rotation(:, :, :, 4) = cos(dip ./ 2);

% Visit slices from left to right. Omit only the -rmi line for the flat comparison.
result = g2s('-a', 'ds', '-ti', ti, '-di', di, '-dt', 1, ...
             '-sp', single(x), ...
             '-rmi', rotation, ...
             '-n', 48, '-th', 0, '-f', 0.01, '-s', 1927, '-j', 1);
simulation = result.simulation;
assert(isequal(simulation(:, :, 1), ti(:, :, 1)))

% Pad the background to close the two surfaces at the grid edges.
figure
grids = {ti, simulation};
titles = {'Flat layers', 'DS simulation'};
for i = 1:2
    subplot(1, 2, i)
    volume = permute(grids{i}, [2 3 1]);
    padded = zeros(size(volume) + 2);
    padded(2:end-1, 2:end-1, 2:end-1) = volume;
    patch(isosurface(padded, 0.5), 'FaceColor', [0.53 0.81 0.98], 'EdgeColor', 'none')
    axis equal tight off
    view(18, 17)
    camlight headlight
    lighting flat
    title(titles{i})
end
