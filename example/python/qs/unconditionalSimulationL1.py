import numpy
from PIL import Image
import requests
from io import BytesIO
from g2s import g2s
import matplotlib.pyplot as plt

# load example training image ('stone')
ti = numpy.array(Image.open(BytesIO(requests.get(
    'https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/stone.tiff').content)));

# QS call using G2S, with the default L2 mismatch
resultL2 = g2s('-a','qs',
               '-ti',ti,
               '-di',numpy.zeros((200,200))*numpy.nan,
               '-dt',[0], #Zero for continuous variables
               '-k',1.2,
               '-n',50,
               '-s',100,
               '-j',0.5);

# same call with the L1 mismatch: '-cn',1
# '-l1k' (harmonics), '-l1w' (weights) and '-l1r' (range) keep their default values
resultL1 = g2s('-a','qs',
               '-ti',ti,
               '-di',numpy.zeros((200,200))*numpy.nan,
               '-dt',[0],
               '-k',1.2,
               '-n',50,
               '-s',100,
               '-j',0.5,
               '-cn',1);

#Display results
fig, (ax1, ax2, ax3) = plt.subplots(1, 3,figsize=(10,4))
fig.suptitle('QS Unconditional simulation, L2 and L1 mismatch',size='xx-large')
ax1.imshow(ti)
ax1.set_title('Training image');
ax1.axis('off');
ax2.imshow(resultL2["simulation"])
ax2.set_title('Simulation L2 (default)');
ax2.axis('off');
ax3.imshow(resultL1["simulation"])
ax3.set_title('Simulation L1 (-cn 1)');
ax3.axis('off');
plt.show()
