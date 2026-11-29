
// ===== state exporter (added for the RL bridge): one line per step to <save area>/state.txt =====
if (!variable_instance_exists(id, "exp_n")) { exp_n = 0; exp_id = irandom(999999); }
exp_n += 1;
var _m = variable_instance_exists(id, "minutes") ? minutes : 9;
var _s = variable_instance_exists(id, "seconds") ? seconds : 0;
var _f = variable_instance_exists(id, "mseconds") ? mseconds : 0;
var _run = variable_instance_exists(id, "running") ? running : global.play;
var s = "S|" + string(exp_id) + "|" + string(exp_n) + "|" + string(current_time) + "|" + string(_m) + ":" + string(_s) + ":" + string(_f) + "|" + string(_run) + "|" + string(global.p1score) + "," + string(global.p2score) + "," + string(global.p3score) + "," + string(global.p4score);
s += "|T";
with (objPlayerShooter)
{
    s += ";" + object_get_name(object_index) + "," + string_format(phy_position_x, 1, 2) + "," + string_format(phy_position_y, 1, 2) + "," + string_format(phy_rotation, 1, 2) + "," + string_format(phy_speed_x, 1, 3) + "," + string_format(phy_speed_y, 1, 3) + "," + string(ammo) + "," + string(state) + "," + string(dead) + "," + string(rot) + "," + string(engine) + "," + string(alarm[2]) + "," + string(alarm[3]) + "," + string(loading);
}
s += "|B";
with (objPowerBullet1) { s += ";PB1," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_speed_x, 1, 3) + "," + string_format(phy_speed_y, 1, 3) + "," + string_format(phy_rotation, 1, 1); }
with (objPowerBullet2) { s += ";PB2," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_speed_x, 1, 3) + "," + string_format(phy_speed_y, 1, 3) + "," + string_format(phy_rotation, 1, 1); }
with (objBulletRapid1) { s += ";BR1," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_speed_x, 1, 3) + "," + string_format(phy_speed_y, 1, 3) + "," + string_format(phy_rotation, 1, 1); }
with (objBulletRapid2) { s += ";BR2," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_speed_x, 1, 3) + "," + string_format(phy_speed_y, 1, 3) + "," + string_format(phy_rotation, 1, 1); }
s += "|C";
with (objPowerup) { s += ";" + string(type) + "," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_rotation, 1, 1); }
s += "|K";
with (objPcouch) { s += ";" + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_rotation, 1, 1); }
with (objCrateMetal) { s += ";" + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + string_format(phy_rotation, 1, 1); }
s += "|P";
with (objTree1) { s += ";" + string_format(x, 1, 1) + "," + string_format(y, 1, 1); }
with (objTree2) { s += ";" + string_format(x, 1, 1) + "," + string_format(y, 1, 1); }
s += "|F";
with (objFlagRed) { s += ";R," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + ((owner == noone) ? "-1" : object_get_name(owner.object_index)); }
with (objFlagBlue) { s += ";B," + string_format(phy_position_x, 1, 1) + "," + string_format(phy_position_y, 1, 1) + "," + ((owner == noone) ? "-1" : object_get_name(owner.object_index)); }
s += "|R;" + room_get_name(room);
s += "|G";
with (objJailGate) { s += ";" + string_format(x, 1, 1) + "," + string_format(y, 1, 1) + "," + string(alarm[0]); }
with (objJailGate2) { s += ";" + string_format(x, 1, 1) + "," + string_format(y, 1, 1) + "," + string(alarm[0]); }
// send over TCP to the host (adb reverse tcp:7777 tcp:7777); retry the connection every 2 s
if (!variable_instance_exists(id, "exp_sock")) { exp_sock = -1; exp_retry = 0; }
exp_retry -= 1;
if (exp_sock < 0 && exp_retry <= 0)
{
    exp_sock = network_create_socket(network_socket_tcp);
    if (network_connect_raw(exp_sock, "127.0.0.1", 7777) < 0) { network_destroy(exp_sock); exp_sock = -1; exp_retry = 60; }
}
if (exp_sock >= 0)
{
    var b = buffer_create(string_byte_length(s) + 2, buffer_fixed, 1);
    buffer_write(b, buffer_text, s + "\n");
    if (network_send_raw(exp_sock, b, buffer_tell(b)) < 0) { network_destroy(exp_sock); exp_sock = -1; exp_retry = 60; }
    buffer_delete(b);
}
