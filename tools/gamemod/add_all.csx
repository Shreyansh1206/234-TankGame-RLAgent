// DM controller: original step + exporter; flag controller (objTank2vs2Control): new step (exporter), async + begin step (agent control)
using UndertaleModLib.Compiler;
string dir = "/home/shrey/Documents/234-agent/tools/gamemod/";
string exp = File.ReadAllText(dir + "exporter.gml");
CodeImportGroup group = new(Data);
group.QueueReplace("gml_Object_objControl2vs2DM_Step_0", File.ReadAllText(dir + "orig_DM_Step_0.gml") + "\n" + exp);
group.QueueReplace("gml_Object_objControl2vs2DM_Other_68", File.ReadAllText(dir + "ai_async.gml"));
group.QueueReplace("gml_Object_objControl2vs2DM_Step_1", File.ReadAllText(dir + "ai_beginstep.gml"));
group.QueueReplace("gml_Object_objTank2vs2Control_Step_0", exp);
group.QueueReplace("gml_Object_objTank2vs2Control_Other_68", File.ReadAllText(dir + "ai_async.gml"));
group.QueueReplace("gml_Object_objTank2vs2Control_Step_1", File.ReadAllText(dir + "ai_beginstep.gml"));
group.Import();
Console.WriteLine("all events imported");
