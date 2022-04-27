import numpy as np
import glm
from vispy import app, gloo, visuals,io
from vispy.gloo import gl,Program, VertexBuffer, IndexBuffer
from vispy.util.transforms import perspective, translate, rotate,scale,frustum,perspective,ortho
from vispy.geometry import create_cube,MeshData

class Render(app.Canvas):


	def __init__(self):
		self.vertShader="""
					uniform mat4 model;
					uniform mat4 view;
					uniform mat4 projection;
					attribute vec3 position;
					attribute vec3 normal;
					attribute vec3 color;
					varying vec4 v_color;
					varying vec3 tnorm;
					varying vec3 view_direction;
					void main()
					{
						vec4 pos_in_camera = view*model * vec4(position, 1.0);
					    v_color =vec4(1.0,1.0,1.0,0.5);
					    gl_Position =projection*pos_in_camera;
					    tnorm = normalize((view*model*vec4(normal.xyz, 0.0)).xyz);
						view_direction = normalize(pos_in_camera.xyz);

					}

					"""
		self.fragShder="""
					varying vec4 v_color;
					varying vec3 tnorm;
					varying vec3 view_direction;
					void main()
					{
						float edginess = 1.0 - abs(dot(tnorm, view_direction));
						float opacity = clamp(edginess - 0.30, 0.0, 0.5);
						// Darken compartment at the very edge\n          
						float blackness = pow(edginess, 4.0) - 0.3;
						vec3 c = mix(v_color.xyz*0.8, vec3(0, 0, 0), blackness);
						gl_FragColor = vec4(c, opacity);

					   // gl_FragColor =v_color;//vec4(1.0,0.0,0.0,1.0);
					}
					"""

		app.Canvas.__init__(self, size=(800, 600), title='Colored cube',
				keys='interactive')
		self.phi =0
		self.theta =0
		self.scale=1;
		# vertex =np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],[1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, -1]])*1000
		# face=[[0,1,2],[2,3,0],[0,3,4],[0,4,5],[2,7,4],[3,2,4],[1,0,5],[1,5,6],[4,7,6],[4,6,5],[1,6,7],[2,1,7]]
		# vertexcolor= [[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
		# 	[1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, -1]]
		# self.mesh = MeshData(vertex,face,None,vertexcolor)
		self.mesh = self.loadGeometry("../allobj/997.obj")

		bounds=self.mesh.get_bounds()
		self.center = glm.vec3(bounds[0][1]+bounds[0][0],bounds[1][1]+bounds[1][0],bounds[2][1]+bounds[2][0])/2.0

		view=glm.transpose(glm.lookAt(glm.vec3(0.,0.0,15000.0),glm.vec3(0,0,0),glm.vec3(0.0,-1.0,0)))
		# Add colorbar
		self.programcb = Program(self.vertShader, self.fragShder)
		self.model = translate(-self.center)
		self.programcb['model'] = self.model
		self.programcb['view'] = view    
		gloo.set_viewport(0, 0, self.physical_size[0], self.physical_size[1])
		

		self.programcb['position'] =  self.mesh.get_vertices().tolist()
		# self.programcb['position']=V

		self.programcb['normal'] =   self.mesh.get_vertex_normals().tolist()
		self.indicescb = IndexBuffer(self.mesh.get_faces())
		# self.indicescb = IndexBuffer(I)

		# gl.glEnable(gl.GL_MULTISAMPLE)
		# gloo.set_state(line_smooth=True)
		gloo.set_state(clear_color=(0.0, 0.0, 0.0, 1.00),blend=True,sample_coverage=0.0, blend_func=('src_alpha', 'one_minus_src_alpha'),  depth_test=False)
		self.activate_zoom()
		# self.timer = app.Timer('auto', self.on_timer, start=True)

		self.prepos=[0,0]
		self.show()
		pass

	def addGeometry(self,geometry):

		pass
	def loadGeometry(self,filename):
		V, I, normals, nothing = io.read_mesh(filename)
		# print(normals)
		return MeshData(V,I,None)


	def on_draw(self, event):

		gloo.clear(color=True, depth=True)
		self.programcb.draw('triangles', self.indicescb) # draw the colorbar

	def on_resize(self, event):

		self.activate_zoom()
		self.update()

	def activate_zoom(self):
		gloo.set_viewport(0, 0, self.physical_size[0], self.physical_size[1])
		self.projection = perspective(60.0, self.size[0] / float(self.size[1]),1.0, 150000.0)
		self.programcb['projection'] = self.projection
		
	def on_mouse_move(self, event):
		if event.button==1:
			self.phi += -self.prepos[0]+event.pos[0]
			self.theta +=  -self.prepos[1]+event.pos[1]
			translatemat =translate(self.center)
			rotatex = rotate(self.theta/1.0, (1, 0, 0))
			rotatey = np.dot(rotate(self.phi/1.0, (0, 1, 0)),rotatex)
			translatemat2 =translate(-self.center)

			scalemat = scale((self.scale,self.scale,self.scale))
			self.model = np.dot(np.dot(translatemat2,rotatey),scalemat)
			self.programcb['model'] = self.model
			self.update()
		self.prepos=event.pos

		pass

	def on_mouse_wheel(self,event):
		print(event._delta)

		rotatex = rotate(self.theta/1.0, (1, 0, 0))
		rotatey = np.dot(rotate(self.phi/1.0, (0, 1, 0)),rotatex)
		translatemat2 =translate(-self.center)
		if event._delta[1]>0:
			self.scale=self.scale*1.1
		else:
			self.scale=self.scale*0.9
		scalemat = scale((self.scale,self.scale,self.scale))
		self.model = np.dot(np.dot(translatemat2,rotatey),scalemat)
		self.programcb['model'] = self.model
		self.update()
		pass

if __name__=="__main__":
	win = Render()
	win.show()
	win    
	pass