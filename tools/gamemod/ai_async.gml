// ===== agent control (added for the RL bridge): the host sends 2 bytes per decision over the exporter socket:
// byte0 = mask of tanks the agent controls, byte1 = which of those keys are down.
// bit order: 0 red-top O, 1 red-mid Z, 2 red-bottom U, 3 blue-top I, 4 blue-mid X, 5 blue-bottom P
if (ds_map_find_value(async_load, "type") == network_type_data)
{
    var buf = ds_map_find_value(async_load, "buffer");
    var sz = ds_map_find_value(async_load, "size");
    if (sz >= 2)
    {
        global.ai_mask = buffer_peek(buf, sz - 2, buffer_u8);
        global.ai_bits = buffer_peek(buf, sz - 1, buffer_u8);
    }
}
