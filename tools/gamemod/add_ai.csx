// adds the agent-control events to objControl2vs2DM (Async Networking = Other_68, Begin Step = Step_1)
using UndertaleModLib.Compiler;
string dir = "/home/shrey/Documents/234-agent/tools/gamemod/";
CodeImportGroup group = new(Data);
group.QueueReplace("gml_Object_objControl2vs2DM_Other_68", File.ReadAllText(dir + "ai_async.gml"));
group.QueueReplace("gml_Object_objControl2vs2DM_Step_1", File.ReadAllText(dir + "ai_beginstep.gml"));
group.Import();
Console.WriteLine("ai events imported");
