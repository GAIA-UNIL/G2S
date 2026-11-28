%load data
ti=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/stone.tiff');

% QS call using G2S, with the default L2 mismatch
resultL2 = g2s('-a','qs','-ti',ti,'-di',nan(200,200),'-dt',[0],'-k',1.2,'-n',50,'-s',100,'-j',0.5);

% same call with the L1 mismatch: '-cn',1
% '-l1k' (harmonics), '-l1w' (weights) and '-l1r' (range) keep their default values
resultL1 = g2s('-a','qs','-ti',ti,'-di',nan(200,200),'-dt',[0],'-k',1.2,'-n',50,'-s',100,'-j',0.5,'-cn',1);

%Display results
sgtitle('Unconditional simulation, L2 and L1 mismatch');
subplot(1,3,1);
imshow(ti);
title('Training image');
subplot(1,3,2);
imshow(resultL2.simulation);
title('Simulation L2 (default)');
subplot(1,3,3);
imshow(resultL1.simulation);
title('Simulation L1 (-cn 1)');
