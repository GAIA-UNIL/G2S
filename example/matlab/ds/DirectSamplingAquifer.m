% Folded aquifer, inspired by Mariethoz and Kelly (2011), Figure 11b,d.
% https://doi.org/10.1029/2011WR010412. The locations are estimates from
% panel a. The central conditioning section and simulation path are ours.

% Arrays use (z, y, x), with z increasing upwards.
ti = zeros(40, 40, 40, 'single');
for base = [3 16 29]
    ti(base + (1:6), :, :) = 1;
end

% Zero-based x, y, z and signed dip in degrees.
observations = [45 0 40 60; 100 0 85 -20; 160 0 50 -40; ...
                 0 149 70 -50; 60 149 40 15; 120 149 80 45];
sz = [120 150 180];
z = (0:119)';
y = 0:149;
x = reshape(0:179, 1, 1, []);
sine = zeros(sz);
cosine = zeros(sz);
nearest2 = inf(sz);
for k = 1:size(observations, 1)
    m = observations(k, :);
    d2 = (x - m(1)).^2 + (y - m(2)).^2 + (z - m(3)).^2;
    nearest2 = min(nearest2, d2);
    weight = 1 ./ max(d2, 1e-10);
    sine = sine + weight .* sin(deg2rad(m(4)));
    cosine = cosine + weight .* cos(deg2rad(m(4)));
end

% Equations 4 and 5, using the grid diagonal for S.
% Draw the random numbers in x, y, z order, as in the Python example.
angles = RandStream('mt19937ar', 'Seed', 42);
noise = permute(rand(angles, 180, 150, 120), [3 2 1]);
tolerance = deg2rad(90) .* sqrt(nearest2) ./ norm(sz);
dip = atan2(sine, cosine) + tolerance .* (2 .* noise - 1);
rotation = zeros([sz 4], 'single');
rotation(:, :, :, 2) = -sin(dip ./ 2);
rotation(:, :, :, 4) = cos(dip ./ 2);

% Start at x = 90 (MATLAB column 91) and simulate outwards.
di = nan(sz, 'single');
section = repmat(ti(:, :, 1), 3, 4);
di(:, :, 91) = section(:, 1:150);
order = RandStream('mt19937ar', 'Seed', 1927);
priority = abs(x - 90) + permute(rand(order, 180, 150, 120), [3 2 1]);
result = g2s('-a', 'ds', '-ti', ti, '-di', di, '-dt', 1, ...
             '-rmi', rotation, '-sp', single(priority), ...
             '-ki', ones(5, 5, 5, 'single'), ...
             '-n', 25, '-th', 0.1, '-f', 0.0008, '-s', 1927, '-j', 4);
simulation = result.simulation;
assert(isequal(simulation(:, :, 91), di(:, :, 91)))

% Render only the beds. Padding closes the exposed edges.
figure
grids = {ti, simulation};
titles = {'Three beds', 'Folded aquifer'};
for i = 1:2
    subplot(1, 2, i)
    cells = permute(grids{i}, [2 3 1]);
    padded = zeros(size(cells) + 2);
    padded(2:end-1, 2:end-1, 2:end-1) = cells;
    patch(isosurface(padded, 0.5), 'FaceColor', [0.76 0.83 0.90], 'EdgeColor', 'none')
    axis equal tight off
    view(24, 13)
    camlight headlight
    lighting gouraud
    title(titles{i})
end
