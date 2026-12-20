threadgroup float scratch[256];
kv_transform(x,params,output,thread_position_in_grid.x,INVERSE!=0,scratch);
