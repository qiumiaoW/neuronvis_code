import glutils ,glm   #Common OpenGL utilities,see glutils.py
import sys, random, math,os,time
import OpenGL
from OpenGL.GL import *
from OpenGL.GL.shaders import *
import numpy as np
import glfw,glm
import trimesh
import Node

neuronVertShader = """
#version 330 core
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
attribute vec3 position;
uniform vec3 color;
out vec4 v_color;

void main (void) {
	v_color =vec4(color,1.0);
	vec4 pos  = projection * view * model * vec4(position,1.0);
	gl_Position=pos;
}
"""

neuronFragShader = """
#version 330 core

in vec4 v_color;
void main()
{
	gl_FragColor = v_color;
}	
"""
vertShader="""
			#version 330 core

			layout (location = 0) in vec3 position;
			layout (location = 1) in vec3 normal;
			layout (location = 2) in vec3 color;
			uniform mat4 model;
			uniform mat4 view;
			uniform mat4 projection;
			out vec4 v_color;
			out vec3 tnorm;
			out vec3 view_direction;
			void main()
			{

				vec4 pos_in_camera = view*model * vec4(position, 1.0);
				v_color =vec4(1.0,1.0,1.0,0.5);
				gl_Position =projection*pos_in_camera;
				tnorm = normalize((view*model*vec4(normal.xyz, 0.0)).xyz);
				view_direction = normalize(pos_in_camera.xyz);

			}
			"""
fragShder="""
			#version 330 core
			in vec4 v_color;
			in vec3 tnorm;
			in vec3 view_direction;
			void main()
			{
				float edginess = 1.0 - abs(dot(tnorm, view_direction));
				float opacity = clamp(edginess - 0.30, 0.0, 0.5);
				// Darken compartment at the very edge\n          
				float blackness = pow(edginess, 4.0) - 0.3;
				vec3 c = mix(v_color.xyz*0.8, vec3(0, 0, 0), blackness);
				gl_FragColor = vec4(c, opacity);
			//	gl_FragColor = v_color;
			}
			"""

class GeometryGLHandle:
	def __init__(self):
		self.submit=False
		self.program=None
		pass
	def setGeometry(self,geometry):
		self.Geometry = geometry
		pass
	def Submit(self):
		if not self.submit:
			## do submit

			self.program = glutils.loadShaders(vertShader, fragShder)
			# self.program = glutils.loadShaders(strVS, strFS)
			glUseProgram(self.program)
				
			# set up vertex array object (VAO)
			self.vao = glGenVertexArrays(1)
			glBindVertexArray(self.vao)
			self.ebo=glGenBuffers(1);
			# set up VBOs
			vertexData = np.array(self.Geometry.vertex, np.float32).reshape(-1)
			self.vertexBuffer = glGenBuffers(3)
			glBindBuffer(GL_ARRAY_BUFFER, self.vertexBuffer[0])
			glBufferData(GL_ARRAY_BUFFER, 4*vertexData.size, vertexData, 
						GL_STATIC_DRAW)
			loc = glGetAttribLocation(self.program, b"position")
			glEnableVertexAttribArray(loc)
			glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, 0, None)

			normalData = np.array(self.Geometry.normal, np.float32)
			glBindBuffer(GL_ARRAY_BUFFER, self.vertexBuffer[1])
			glBufferData(GL_ARRAY_BUFFER, 4*normalData.size, normalData, 
						GL_STATIC_DRAW)
			loc = glGetAttribLocation(self.program, b"normal")
			glEnableVertexAttribArray(loc)
			glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, 0, None)


			glBindBuffer(GL_ARRAY_BUFFER, self.vertexBuffer[2])
			glBufferData(GL_ARRAY_BUFFER, 4*normalData.size, normalData, 
						GL_STATIC_DRAW)
			loc = glGetAttribLocation(self.program, b"color")
			glEnableVertexAttribArray(2)
			glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, None)

			indexData = np.array(self.Geometry.index, np.uint32)
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
			glBufferData(GL_ELEMENT_ARRAY_BUFFER, 4*indexData.size, indexData, GL_STATIC_DRAW)
			# unbind VAO
			glBindVertexArray(0)

			self.submit=True
		

class RenderGL:
	def __init__(self,size=(800, 600)):
		# time.sleep(20)
		self.__createWindow__(size)
		self.size=size
		self.geometries=[]
		self.rootMeshHandle = self.loadGeometry(os.path.dirname(__file__)+"/../resource/allobj/997.obj")
		self.rootMeshHandle.name='root'
		bounds=self.rootMeshHandle.Geometry.bound
		self.center = glm.vec3(bounds[1,0]+bounds[0,0],bounds[1,1]+bounds[0,1],bounds[1,2]+bounds[0,2])/2.0
		self.model = glutils.translate(-self.center[0],-self.center[1],-self.center[2])
		eye=[15000,0,0]
		center=[0,0,0]
		up=[0,1,0]
		self.view=  glutils.lookAt(eye,center,up)
		r=size[0]/ float(size[1])

		self.projection = glutils.perspective(60.0, size[0] / float(size[1]),1, 150000.0)
		# self.projection = glutils.ortho(-size[0]*r, size[0]*r, size[0],-size[0], -1500, 1500)
		self.geometries.append(self.rootMeshHandle)
		self.prepos=[0,0]
		self.action=''
		self.rotxangle =0
		self.rotyangle =0
		self.xaxis = glm.vec4(1.0, 0.0, 0.0,1.0)
		self.yaxis = glm.vec4(0.0, 1.0, 0.0,1.0)
		pass

	def loadGeometry(self,filename):
		mesh = trimesh.load(filename)
		geometry = Node.Geometry();
		geometry.vertex = mesh.vertices
		geometry.index = mesh.faces
		geometry.normal = mesh.vertex_normals
		geometry.bound=mesh.bounds
		handle = GeometryGLHandle()
		handle.setGeometry(geometry)
		return handle

	def __createWindow__(self,size):
		# Initialize the library
		if not glfw.init():
			sys.exit()
		glfw.window_hint(glfw.SAMPLES,16)
		# Create a windowed mode window and its OpenGL context
		self.window = glfw.create_window(size[0], size[1], "neuronVis", None, None)
		if not self.window:
			glfw.terminate()
			sys.exit()
	
		# Make the window's context current
		glfw.make_context_current(self.window)
	
		# Install a key handler
		glfw.set_key_callback(self.window, self.on_key)
		glfw.set_window_size_callback(self.window, self.on_resize)
		glfw.set_cursor_pos_callback(self.window,self.on_mouse_callback)
		glfw.set_scroll_callback(self.window,self.on_scroll_callback)
		glfw.set_mouse_button_callback(self.window,self.on_mouse_button_callback)
		
	def __del__(self):
		glfw.terminate()
		pass
	def addGeometry(self,geometry,color=None):
		handle = GeometryGLHandle()
		handle.setGeometry(geometry)
		self.geometries.append(handle)
		pass
	def setLineWidth(self,width):
		pass
	def savepng(self,filename):
		pass
	def run(self):
		# Loop until the user closes the window
		# tri = FirstTriangle()
		glDisable(gl.GL_DEPTH_TEST)
		glEnable(gl.GL_BLEND)
		glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA);
		while not glfw.window_should_close(self.window):
			# Render here
			width, height = glfw.get_framebuffer_size(self.window)
			ratio = width / float(height)
			gl.glViewport(0, 0, width, height)
			gl.glClear(gl.GL_COLOR_BUFFER_BIT|gl.GL_DEPTH_BUFFER_BIT)
			gl.glClearColor(0.0,0.0,0.0,0.0)
			# tri.render()
			for geo in self.geometries:
				geo.Submit()
				glBindVertexArray(geo.vao)
				glUseProgram(geo.program)  
				loc=glGetUniformLocation(geo.program, "model")

				glUniformMatrix4fv(glGetUniformLocation(geo.program, "model"),1, GL_FALSE, self.model.reshape(4,4))
				glUniformMatrix4fv(glGetUniformLocation(geo.program, "view"),1, GL_FALSE, self.view);
				glUniformMatrix4fv(glGetUniformLocation(geo.program, "projection"),1, GL_FALSE, self.projection);

				# glDrawArrays(GL_TRIANGLES, 0, 6)
				glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, geo.ebo)
				indexData = np.array(geo.Geometry.index, np.uint32)
				glDrawElements(GL_TRIANGLES, indexData.size, GL_UNSIGNED_INT,None)
				glBindVertexArray(0)

			# Swap front and back buffers
			glfw.swap_buffers(self.window)
			# Poll for and process events
			glfw.poll_events()

		pass

	def on_key(self,window, key, scancode, action, mods):
		if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
			glfw.set_window_should_close(window,1)
	def on_resize(self,window,w,h):
		self.size=(w,h)
		if h>0:
			self.projection = glutils.perspective(60.0, w / float(h),0.1, 150000.0)

		pass
	def define_rotate_angle(self, touch):
		x_angle = (touch.dx/self.width)*360
		y_angle = -1*(touch.dy/self.height)*360
		return x_angle, y_angle
	
	def on_mouse_callback(self,window, xpos, ypos):

		if self.action=='rotate':
			x  = (xpos*2.0 - self.size[0])/float(self.size[0])
			dx=self.prepos[0]-xpos
			xangle = -dx/float(self.size[0])*360
			y  = (ypos*2.0 - self.size[1])/float(self.size[1])
			dy=self.prepos[1]-ypos
			yangle = -dy/float(self.size[1])*360

			self.rotxangle = yangle
			self.rotyangle = xangle
			rotatex = glm.rotate(glm.mat4(1.0), glm.radians(self.rotxangle), glm.vec3(self.xaxis))
			rotatey = glm.rotate(glm.mat4(1.0), glm.radians(self.rotyangle), glm.vec3(self.yaxis))
			self.yaxis = np.matmul(rotatex,self.yaxis)
			self.xaxis = np.matmul(rotatey,self.xaxis)

			self.view=np.matmul(rotatex,np.matmul(rotatey,self.view))

		self.prepos=(xpos,ypos)
		pass

	def on_scroll_callback(self,window, xoffset, yoffset):
		pass
	def on_mouse_button_callback(self,window, button, action, mods):
		if button is None:
			return
		if action == glfw.PRESS and button == glfw.MOUSE_BUTTON_LEFT:
			self.action='rotate'
			pass
		if action ==glfw.RELEASE:
			self.action=''
			self.rotxangle=0
			self.rotyangle=0
		pass



if __name__ == '__main__':
	import sys
	import glfw
	import OpenGL.GL as gl
	render = RenderGL()
	render.run()




