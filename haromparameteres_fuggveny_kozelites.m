% 1. Adatok generálása
n = 1000; % minták száma
x = rand(1, n) * 2 * pi;  % 0 - 2pi
y = rand(1, n) * 2 * pi;
z = rand(1, n) * 2 - 1;   % -1 - 1

inputs = [x; y; z]; % 3 x N bemenet
targets = sin(x) + cos(y) + z.^2; % célkimenet (1 x N)

% 1b. Az (x, y, z) pontok vizualizálása
figure;
scatter3(x, y, z, 10, targets, 'filled');
xlabel('x'); ylabel('y'); zlabel('z');
title('Véletlenszerűen generált bemeneti pontok');
colorbar;

% 2. Hálózat létrehozása
hiddenLayerSize = 10;
net = feedforwardnet(hiddenLayerSize);

% 2b. Aktivációs függvények beállítása
%net.layers{1}.transferFcn = 'tansig';   % rejtett réteg: tangens-szigmoid
%net.layers{2}.transferFcn = 'purelin';  % kimeneti réteg: lineáris
%net.layers{3}.transferFcn = 'logsig';

% 2c. Tanítási paraméterek beállítása
net.trainParam.epochs = 15;          % max. epoch szám
net.trainParam.goal = 1e-5;           % cél MSE hiba
net.trainParam.showWindow = true;     % tanítási GUI megjelenítése (opcionális)
net.trainParam.showCommandLine = true;

% 3. Tanítás
[net, tr] = train(net, inputs, targets);

view(net);

% 4. Eredmények becslése a tanító adatokra
outputs = net(inputs);

% 5. Hibák számítása
errors = targets - outputs;
mse_error = mean(errors.^2);
target_variance = var(targets);

% 6. Megtanulási arány (%) kiszámítása
accuracy_percent = max(0, 100 * (1 - mse_error / target_variance));

fprintf('Átlagos négyzetes hiba: %.6f\n', mse_error);
fprintf('Tanulási pontosság: %.2f %%\n', accuracy_percent);
fprintf('Ténylegesen lefutott epoch-ok száma: %d\n', tr.num_epochs);

% === 7. Függvényfelület kirajzolása z = 0 esetén ===
[x_grid, y_grid] = meshgrid(linspace(0, 2*pi, 50), linspace(0, 2*pi, 50));
z_fixed = 0;  % z = 0 síkon vizsgáljuk

x_vec = x_grid(:)';
y_vec = y_grid(:)';
z_vec = z_fixed * ones(1, length(x_vec));

input_grid = [x_vec; y_vec; z_vec];
predicted = net(input_grid);
true_vals = sin(x_vec) + cos(y_vec) + z_vec.^2;

% Átalakítás a plothoz
Z_pred = reshape(predicted, size(x_grid));
Z_true = reshape(true_vals, size(x_grid));

% === 8. Megjelenítés ===
figure;

subplot(1,2,1);
surf(x_grid, y_grid, Z_true);
title('Eredeti függvény: f(x,y,z=0)');
xlabel('x'); ylabel('y'); zlabel('f(x,y,0)');

subplot(1,2,2);
surf(x_grid, y_grid, Z_pred);
title('Neurális háló becslése');
xlabel('x'); ylabel('y'); zlabel('becsült f(x,y,0)');