=====================
 neuronVis
=====================

----------------------------------------------------------------
 visualization library for mouse neuron based on vispy 
----------------------------------------------------------------

:Author: XiaoFei WANG
:Contact: xfwang@ion.ac.cn
:Date: 27 April 2022
:Copyright: `GFDLv1.2+ <http://www.gnu.org/licenses/fdl.html>`_
:Version: 1.0

neuronVis is a tool for mouse neuron visualization which is based on vispy(gloo).

USAGE
======

git clone https://gitee.com/bigduduwxf/neuron-vis.git

Download the resource from http://10.10.31.25/source/neuronVis/resource.rar and decompressed to the directory neuronvis 

.. code:: bash



    import neuronVis as nv
    neuronvis = nv.neuronVis()
    neuronvis.addRegion('CA2',[0.5,1.0,0.5])
    neuronvis.addNeuron('./resource/033.swc')
    neuronvis.addNeuron('./resource/192092-012.swc',[1.0,1.0,0.0])
    neuronvis.render


Authors
=======

*XiaoFei Wang <xfwang@ion.ac.cn>

