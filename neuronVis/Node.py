from vispy.geometry import MeshData

class Node:
	def __init__(self):
		self.children=[]

	def addChild(self,node):
		self.children.append(node)

class Geometry(Node):
	def __init__(self):
		#lines for neurons
		#triangles for region and soma
		self.drawModel='triangles'
		pass
	def 
if __name__=="__main__":
	pass