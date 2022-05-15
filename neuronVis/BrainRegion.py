import json,os
class BrainRegion:
	def __init__(self,jsonobj=None):
		self.json=None
		self.children=[]
		self.ID=''
		self.parentID=''
		self.name=''
		if jsonobj is None:
			with open(os.path.dirname(__file__)+"/../resource/1.json") as jsonfile:
				self.json=json.load(jsonfile)['msg']
				self.ID=self.json[0]['id']
				self.parentID=self.json[0]['parent_structure_id']
				self.name=self.json[0]['acronym']
				self.childrenjson=self.json[0]['children']
		else:
			self.ID=jsonobj['id']
			self.parentID=jsonobj['parent_structure_id']
			self.name=jsonobj['acronym']
			self.childrenjson=jsonobj['children']
			pass
		self.parse(self.childrenjson)
		
	def parse(self,json=None):
		for child in self.childrenjson:
			self.children.append(BrainRegion(child))

	def getRegion(self,name='root'):
		res=None
		if self.name==name:
			# self.print()
			res=self
		else:
			for child in self.children:
				res = child.getRegion(name)
				if res:
					break
		return res

	def getList(self,res):
		for child in self.children:
			res.append([child.name,child.ID])
			child.getList(res)

	def getRegionList(self,name='root'):
		br = self.getRegion(name)
		res=[]
		res.append([br.name,br.ID])
		br.getList(res)
		return res

	def print(self):
		print(self)
		for child in self.children:
			child.print()

	def __str__(self):
		return (str(self.ID)+" "+self.name+" "+str(self.parentID))

if __name__=="__main__":
	br = BrainRegion()
	subbr= br.getRegion('grv of CBX')
	subbr.print()

	res=[]
	subbrlist=br.getRegionList('grv of CBX')
	print(subbrlist)
	pass
