if (running)
{
    mseconds -= 1;
    if (mseconds == 0)
    {
        seconds -= 1;
        mseconds = 30;
    }
    if (seconds < 0 && minutes > 0 && running)
    {
        seconds = 59;
        minutes -= 1;
    }
    if (minutes == 0 && seconds < 1)
    {
        running = false;
        if (global.sound == true)
        {
            audio_play_sound(sfxHorn, 100, false);
        }
        alarm[0] = 30;
    }
}
if (minutes < 1)
{
    if (seconds == 5 && sound == true)
    {
        sound = false;
        alarm[1] = 1;
    }
}
if (global.p1score == 3 && running == true)
{
    if (instance_exists(objShield1))
    {
        with (objShield1)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield2))
    {
        with (objShield2)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield3vs))
    {
        with (objShield3vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield4vs))
    {
        with (objShield4vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield5vs))
    {
        with (objShield5vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield6vs))
    {
        with (objShield6vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objPlayerShooter))
    {
        objPlayerShooter.state = 1;
    }
    if (instance_exists(objPaintballParent))
    {
        objPaintballParent.state = 1;
    }
    running = false;
    if (instance_exists(objDrawScore2))
    {
        objDrawScore2.running = false;
    }
    if (instance_exists(objPdrawScore2))
    {
        objPdrawScore2.running = false;
    }
    global.player1 = global.p1score;
    global.player2 = global.p2score;
    global.player3 = global.p3score;
    global.player4 = global.p4score;
    var winner = instance_create_layer((room_width / 2) - 380, (room_height / 2) + 200, "Instances_3", objCupWinner);
    with (winner)
    {
        sprite_index = sprWinnerRed;
    }
    var winner2 = instance_create_layer((room_width / 2) - 380, (room_height / 2) - 200, "Instances_3", objCupWinner);
    with (winner2)
    {
        sprite_index = sprWinnerYellow;
    }
}
if (global.p2score == 3 && running == true)
{
    if (instance_exists(objShield1))
    {
        with (objShield1)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield2))
    {
        with (objShield2)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield3vs))
    {
        with (objShield3vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield4vs))
    {
        with (objShield4vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield5vs))
    {
        with (objShield5vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objShield6vs))
    {
        with (objShield6vs)
        {
            instance_destroy();
        }
    }
    if (instance_exists(objPlayerShooter))
    {
        objPlayerShooter.state = 1;
    }
    if (instance_exists(objPaintballParent))
    {
        objPaintballParent.state = 1;
    }
    running = false;
    if (instance_exists(objDrawScore2))
    {
        objDrawScore2.running = false;
    }
    if (instance_exists(objPdrawScore2))
    {
        objPdrawScore2.running = false;
    }
    global.player1 = global.p1score;
    global.player2 = global.p2score;
    global.player3 = global.p3score;
    global.player4 = global.p4score;
    var winner = instance_create_layer((room_width / 2) + 380, (room_height / 2) - 200, "Instances_3", objCupWinner);
    with (winner)
    {
        sprite_index = sprWinnerBlue;
    }
    var winner2 = instance_create_layer((room_width / 2) + 380, (room_height / 2) + 200, "Instances_3", objCupWinner);
    with (winner2)
    {
        sprite_index = sprWinnerGreen;
    }
}

// ===== state exporter (added for the RL bridge): one line per step to <save area>/state.txt =====
if (!variable_instance_exists(id, "exp_n")) { exp_n = 0; exp_id = irandom(999999); }
exp_n += 1;
var s = "S|" + string(exp_id) + "|" + string(exp_n) + "|" + string(current_time) + "|" + string(minutes) + ":" + string(seconds) + ":" + string(mseconds) + "|" + string(running) + "|" + string(global.p1score) + "," + string(global.p2score) + "," + string(global.p3score) + "," + string(global.p4score);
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
s += "|P";
with (objTree1) { s += ";" + string_format(x, 1, 1) + "," + string_format(y, 1, 1); }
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
