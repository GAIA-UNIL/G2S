import numpy
from g2s import g2s
import matplotlib.pyplot as plt

# Use the same binary horizontal and vertical stripes as the MATLAB example.
stripes = (numpy.sin(numpy.arange(1, 151)) > 0).astype(numpy.float32)
ti1 = numpy.tile(stripes[:, None], (1, 150))
ti2 = numpy.rot90(ti1).copy()

# QS call using only the horizontal lines as TI
_schema_result = g2s('-a','qs',
                         '-ti',ti1,
                         '-di',numpy.zeros((150,150))*numpy.nan,
                         '-dt',[1], #1 for categorical variable
                         '-k',1.2,
                         '-n',25,
                         '-j',0.5);
simulation1 = _schema_result["simulation"]
index1 = _schema_result["indexmap"]

# QS call using both horizontal and vertical lines as TI's
_schema_result = g2s('-a','qs',
                         '-ti',[ti1,ti2],
                         '-di',numpy.zeros((150,150))*numpy.nan,
                         '-dt',[1],
                         '-k',1.2,
                         '-n',25,
                         '-j',0.5);
simulation2 = _schema_result["simulation"]
index2 = _schema_result["indexmap"]

#Display results
fig, ([[ax1,ax2],[ax3,ax4]]) = plt.subplots(2,2,figsize=(10,10),sharex = True,sharey = True)
fig.suptitle('QS Multiple TI simulation',size='xx-large')
ax1.imshow(ti1)
ax1.set_title('Training image 1');
ax1.axis('off');
ax2.imshow(ti2)
ax2.set_title('Training image 2');
ax2.axis('off');
ax3.imshow(simulation1)
ax3.set_title('Simulation 1');
ax3.axis('off');
ax4.imshow(simulation2)
ax4.set_title('Simulation 2');
ax4.axis('off');
