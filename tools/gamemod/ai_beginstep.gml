// ===== agent control: apply the latest command before any tank's Step event (so keyboard_check_pressed sees it this frame)
if (!variable_global_exists("ai_mask")) { global.ai_mask = 0; global.ai_bits = 0; global.ai_down = 0; }
var keys = [ord("O"), ord("Z"), ord("U"), ord("I"), ord("X"), ord("P")];
for (var i = 0; i < 6; i++)
{
    var b = 1 << i;
    var want = ((global.ai_mask & b) != 0) && ((global.ai_bits & b) != 0);
    var have = (global.ai_down & b) != 0;
    if (want && !have) { keyboard_key_press(keys[i]); global.ai_down |= b; }
    else if (!want && have) { keyboard_key_release(keys[i]); global.ai_down &= ~b; }
}
