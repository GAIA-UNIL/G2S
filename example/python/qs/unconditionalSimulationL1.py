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

# L1 with explicit settings: 5 harmonics, minimax weights, range of the 8-bit image
# more harmonics are closer to the true L1 and cost more (about x3 the time of L2 for 5)
resultL1Custom = g2s('-a','qs',
               '-ti',ti,
               '-di',numpy.zeros((200,200))*numpy.nan,
               '-dt',[0],
               '-k',1.2,
               '-n',50,
               '-s',100,
               '-j',0.5,
               '-cn',1,
               '-l1k',5,
               '-l1w','minimax',
               '-l1r','0:255');

#Display results
fig, axes = plt.subplots(1, 4,figsize=(13,4))
fig.suptitle('QS Unconditional simulation, L2 and L1 mismatch',size='xx-large')
images=[ti, resultL2["simulation"], resultL1["simulation"], resultL1Custom["simulation"]]
titles=['Training image','L2 (default)','L1 (-cn 1)','L1, 5 harmonics, minimax']
for ax, image, title in zip(axes, images, titles):
    ax.imshow(image)
    ax.set_title(title);
    ax.axis('off');
plt.show()
